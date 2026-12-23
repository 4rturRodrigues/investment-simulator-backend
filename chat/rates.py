import csv
import logging
import unicodedata
from datetime import datetime
from decimal import Decimal, InvalidOperation

import httpx
from django.utils import timezone

from .models import RateSnapshot

logger = logging.getLogger(__name__)
BCB_SERIES = {'Selic': 1178, 'CDI': 4389}
TREASURY_URL = (
    'https://www.tesourotransparente.gov.br/ckan/dataset/df56aa42-484a-4a59-8184-7676580c81e3'
    '/resource/796d2059-14e9-44e3-80c9-2d9e30b405c1/download/precotaxatesourodireto.csv'
)
TREASURY_TITLES = (
    'Tesouro Prefixado', 'Tesouro IPCA+', 'Tesouro IPCA+ com Juros Semestrais',
)


def parse_date(value):
    return datetime.strptime(value, '%d/%m/%Y').date()


def quote(value, observed, maturity=None):
    rate = Decimal(str(value).replace(',', '.'))
    if not rate.is_finite():
        raise ValueError('Taxa não finita.')
    return {
        'rate': str(rate), 'observed': observed.isoformat(),
        'maturity': maturity.isoformat() if maturity else None,
    }


def treasury_quotes(client, today):
    with client.stream('GET', TREASURY_URL) as response:
        response.raise_for_status()
        rows = csv.reader(response.iter_lines(), delimiter=';')
        header = next(rows, [])
        columns = [
            unicodedata.normalize('NFKD', column.lstrip('\ufeff').strip().lower())
            .encode('ascii', 'ignore').decode()
            for column in header
        ]
        title_index, maturity_index, date_index, rate_index = (
            columns.index(column)
            for column in ('tipo titulo', 'data vencimento', 'data base', 'taxa compra manha')
        )
        newest = None
        quotes = {}
        for row in rows:
            try:
                title = row[title_index].strip()
                maturity = parse_date(row[maturity_index])
                observed = parse_date(row[date_index])
                if observed > today or maturity <= today:
                    continue
                if newest is None or observed > newest:
                    newest = observed
                    quotes.clear()
                if observed == newest and title in TREASURY_TITLES:
                    if title not in quotes or maturity.isoformat() < quotes[title]['maturity']:
                        quotes[title] = quote(row[rate_index], observed, maturity)
            except (IndexError, ValueError, InvalidOperation):
                continue
    return quotes


def fetch_quotes(today):
    quotes = {}
    with httpx.Client(timeout=8, follow_redirects=True) as client:
        for name, series in BCB_SERIES.items():
            try:
                response = client.get(
                    f'https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series}/dados/ultimos/1',
                    params={'formato': 'json'},
                )
                response.raise_for_status()
                entry = response.json()[0]
                observed = parse_date(entry['data'])
                if observed <= today:
                    quotes[name] = quote(entry['valor'], observed)
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, InvalidOperation):
                logger.warning('Não foi possível atualizar a referência %s.', name)
        try:
            quotes.update(treasury_quotes(client, today))
        except (httpx.HTTPError, ValueError, csv.Error):
            logger.warning('Não foi possível atualizar as referências do Tesouro Direto.')
    return quotes


def daily_quotes():
    today = timezone.localdate()
    snapshot, created = RateSnapshot.objects.get_or_create(day=today)
    if created:
        previous = RateSnapshot.objects.filter(day__lt=today).exclude(quotes={}).order_by('-day').first()
        quotes = {**(previous.quotes if previous else {}), **fetch_quotes(today)}
        snapshot.quotes = {
            name: value for name, value in quotes.items()
            if not value['maturity'] or value['maturity'] > today.isoformat()
        }
        snapshot.save(update_fields=['quotes'])
    if snapshot.quotes:
        return snapshot.quotes
    previous = RateSnapshot.objects.filter(day__lt=today).exclude(quotes={}).order_by('-day').first()
    return {
        name: value for name, value in (previous.quotes if previous else {}).items()
        if not value['maturity'] or value['maturity'] > today.isoformat()
    }
