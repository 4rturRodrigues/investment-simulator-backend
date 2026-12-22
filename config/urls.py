from django.urls import path
from chat.views import ChatSessionView, ChatView, ConversationListView, ConversationView, HealthView, ToolsView

urlpatterns = [
    path('api/health/', HealthView.as_view()),
    path('api/chat/session/', ChatSessionView.as_view()),
    path('api/chat/', ChatView.as_view()),
    path('api/tools/', ToolsView.as_view()),
    path('api/conversations/', ConversationListView.as_view()),
    path('api/conversations/<uuid:pk>/', ConversationView.as_view()),
]
