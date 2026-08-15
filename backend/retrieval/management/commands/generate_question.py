"""
Alias for generate_questions command.

Usage:
    python manage.py generate_question
"""

from retrieval.management.commands.generate_questions import Command as GenerateQuestionsCommand


class Command(GenerateQuestionsCommand):
    help = (
        "Generate hypothetical questions for document chunks (alias for generate_questions)."
    )
