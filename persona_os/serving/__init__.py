"""FastAPI serving layer for Persona OS.

Install extras:  pip install 'persona-os[serve]'
"""
from persona_os.serving.server import PersonaServer

__all__ = ["PersonaServer"]
