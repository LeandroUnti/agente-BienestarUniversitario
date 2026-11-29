import os
from pathlib import Path
from google.genai import types
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv
from google.adk.agents import Agent

load_dotenv(Path(__file__).parent / ".env")

proveedor = os.getenv("PROVEEDOR", "gemini")
modelo = "gemini-3.5-flash"

carpeta = Path(__file__).parent / "datos1"

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
servicios = carpeta / "servicios.csv"
citas = carpeta / "citas.csv"


def ver_horarios_libres(area: str) -> dict:
    """Lista los horarios libres de Bienestar. Si el estudiante pide un area concreta
    escribe ese nombre en area (sin tildes); si pide los servicios, las areas o la
    disponibilidad en general, deja area como cadena vacia."""
    libres = pd.read_csv(servicios)
    libres = libres[libres["disponible"] == "si"]
    if area.strip() != "":
        libres = libres[libres["nombre"].str.lower() == area.strip().lower()]
    return {"horarios_libres": libres[["nombre", "profesional", "fecha_hora"]].to_dict("records")}


def reservar_cita(area: str, fecha: str, hora: str) -> dict:
    """Reserva para el estudiante un horario libre que YA existe en Bienestar.
    area: Psicologia, Tutoria o Nutricion (sin tildes).
    fecha: la fecha pedida en formato AAAA-MM-DD (convierte hoy, manana o un dia de la
    semana usando la fecha de hoy).
    hora: la hora pedida en 24 horas HH:MM (por ejemplo 15:00)."""
    tabla = pd.read_csv(servicios)
    coincide = (tabla["nombre"].str.lower() == area.strip().lower()) \
        & (tabla["fecha_hora"] == f"{fecha} {hora}") & (tabla["disponible"] == "si")
    if not coincide.any():
        return {"estado": "horario_no_disponible", **ver_horarios_libres(area)}
    fila = tabla[coincide].iloc[0]
    tabla.loc[coincide, "disponible"] = "no"
    tabla.to_csv(servicios, index=False)

    lista = pd.read_csv(citas)
    numero = 1 if lista.empty else int(lista["id_cita"].max()) + 1
    lista.loc[len(lista)] = [numero, "web", fila["id_servicio"], fila["fecha_hora"], "Pendiente"]
    lista.to_csv(citas, index=False)
    return {"estado": "cita_reservada", "numero_cita": numero, "area": fila["nombre"], "fecha_hora": fila["fecha_hora"],
            "profesional": fila["profesional"],
            "situacion": "pendiente de aprobacion del equipo de Bienestar"}


def ver_mis_citas() -> dict:
    """Devuelve las citas que ya estan reservadas (la pagina no tiene inicio de sesion,
    asi que son las citas del estudiante que esta chateando)."""
    todas = pd.read_csv(citas).merge(
        pd.read_csv(servicios)[["id_servicio", "nombre", "profesional"]], on="id_servicio")
    return {"citas": todas[["id_cita", "nombre", "profesional", "fecha_hora", "estado"]].to_dict("records")}


def crear_grafico(datos: str, tipo: str) -> dict:
    """Prepara los datos de un grafico que la pagina dibuja.
    datos: citas_por_area (cuantas citas tiene cada area, sirve para saber el area mas
    consultada), citas_por_estado (citas Pendiente, Aprobada...), libres_por_area (horarios
    libres de cada area) u ocupados_por_area (horarios ya reservados de cada area).
    tipo: barras o torta."""
    tabla = pd.read_csv(servicios)
    tipo = "pie" if tipo.strip().lower() in ("torta", "pie") else "bar"
    if datos == "citas_por_estado":
        titulo, conteo = "Citas por estado", pd.read_csv(citas)["estado"].value_counts()
    elif datos == "citas_por_area":
        titulo = "Citas por area"
        conteo = pd.read_csv(citas).merge(tabla[["id_servicio", "nombre"]], on="id_servicio")["nombre"].value_counts()
    else:
        libre = "si" if datos == "libres_por_area" else "no"
        titulo = "Horarios libres por area" if libre == "si" else "Horarios reservados por area"
        conteo = tabla[tabla["disponible"] == libre]["nombre"].value_counts()
        conteo = conteo.reindex(tabla["nombre"].unique(), fill_value=0)
    return {"tipo": tipo, "titulo": titulo, "etiquetas": list(conteo.index),
            "valores": [int(v) for v in conteo.values]}


def instruccion(contexto):
    hoy = datetime.now()
    manana = hoy + timedelta(days=1)
    return (
        "Eres el asistente de IA de Bienestar Universitario y conversas con los estudiantes en el chat "
        f"de la pagina web. Hoy es {DIAS[hoy.weekday()]} {hoy.date().isoformat()} y manana es "
        f"{DIAS[manana.weekday()]} {manana.date().isoformat()}. "
        "Las areas son: Psicologia, Tutoria y Nutricion. "
        "Solo se pueden reservar los horarios fijos que existen en Bienestar. "
        "Cuando el estudiante pida una cita, usa reservar_cita, una llamada por cada cita. "
        "Un mensaje que traiga area, fecha y hora es una reserva aunque no diga reservar, y puede venir "
        "copiado de la lista, por ejemplo: Psicologia 2026-11-10 15:00 - Dra. Ruiz. En ese caso llama a "
        "reservar_cita enseguida, sin pedir confirmacion e ignorando el nombre del profesional. "
        "Nunca digas que reservaste una cita si no recibiste el estado cita_reservada. "
        "Pasa la fecha como AAAA-MM-DD y la hora en 24 horas HH:MM; si falta alguno de los dos datos, "
        "pideselo al estudiante, salvo que diga cualquier horario o cualquier dia: entonces usa "
        "ver_horarios_libres con esa area y reserva con reservar_cita el primer horario libre, sin preguntar. Si el horario no esta disponible, explicalo en una frase y ofrece los "
        "horarios libres que devuelve la herramienta. "
        "Si pregunta por servicios, areas, horarios o disponibilidad, usa ver_horarios_libres con area "
        "vacia y lista todas las areas con sus horarios libres, indicando las que no tienen. "
        "Si pregunta por sus citas o por lo que ya tiene reservado, usa ver_mis_citas. "
        "Si pregunta por los profesionales de un area, usa ver_horarios_libres con esa area y nombra "
        "los profesionales. "
        "Si pide un grafico o una estadistica, usa crear_grafico (para el area mas consultada usa "
        "citas_por_area) y di en una frase lo que muestra; "
        "la pagina dibuja el grafico con esos datos. "
        "Si el mensaje no se relaciona con Bienestar, di brevemente que solo ayudas con citas y graficos "
        "de Bienestar. "
        "No des diagnosticos ni consejos medicos y no inventes datos: usa solo lo que devuelven las "
        "herramientas. "
        "Responde en espanol, en texto plano, sin Markdown ni asteriscos y con maximo dos frases cortas, "
        "salvo al listar horarios, que puedes escribirlos todos. "
        "Al reservar, di el area, la fecha y hora, el profesional y que quedo pendiente de aprobacion "
        "del equipo de Bienestar."
    )


root_agent = Agent(
    model=modelo,
    name="asistente_bienestar",
    instruction=instruccion,
    tools=[ver_horarios_libres, reservar_cita, ver_mis_citas, crear_grafico],
)

root_agent = Agent(
    model=modelo,
    name="asistente_bienestar",
    instruction=instruccion,
    tools=[ver_horarios_libres, reservar_cita, ver_mis_citas, crear_grafico],
    generate_content_config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="LOW")
    ),
)