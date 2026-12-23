from django.core.management.base import BaseCommand

from chat.rates import daily_quotes


class Command(BaseCommand):
    help = 'Atualiza as referências de rentabilidade do dia, se ainda não consultadas.'

    def handle(self, *args, **options):
        quotes = daily_quotes()
        self.stdout.write(f'Referências disponíveis: {len(quotes)}.')
