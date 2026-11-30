from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google.adk.runners import InMemoryRunner

from agente import root_agent

app = FastAPI()
ejecutor = InMemoryRunner(agent=root_agent)   # el que le pasa las preguntas al agente

class Pregunta(BaseModel):
    texto: str

@app.get("/")
def mostrar_pagina():
    # no-store: el navegador no guarda copia de la página, siempre carga la última
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})

@app.post("/chat")
async def chat(pregunta: Pregunta):
    eventos = await ejecutor.run_debug(pregunta.texto, quiet=True)

    texto_respuesta = ""
    datos_grafico = None
    for evento in eventos:
        # ¿El agente usó la herramienta crear_grafico?
        for resultado in evento.get_function_responses():
            # solo se dibuja si la herramienta devolvio un grafico (no el aviso de falta_registro)
            if resultado.name == "crear_grafico" and "etiquetas" in resultado.response:
                datos_grafico = resultado.response
        # El evento final trae el texto de la respuesta
        if evento.is_final_response():
            texto_respuesta = evento.content.parts[0].text

    return {"respuesta": texto_respuesta, "grafico": datos_grafico}