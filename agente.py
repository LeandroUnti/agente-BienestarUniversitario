import csv
import os
import unicodedata
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.tools import ToolContext
from google.adk.models.lite_llm import LiteLlm

load_dotenv(Path(__file__).parent / ".env")

modelo = LiteLlm(
    model="openai/gpt-4.1-mini",
    api_key=os.getenv("OPENIA_KEY_API"),
)

carpeta = Path(__file__).parent / "datos1"

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
servicios = carpeta / "servicios.csv"
citas = carpeta / "citas.csv"
estudiantes = carpeta / "estudiantes.csv"
consultas = carpeta / "consultas.csv"   # una fila cada vez que alguien consulta la disponibilidad de un area


def _norm(texto) -> str:
    """Minusculas y sin tildes, para comparar nombres de areas."""
    t = unicodedata.normalize("NFD", str(texto).strip().lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _sin_registro(tool_context: ToolContext):
    """Si el estudiante aun no se registro devuelve el aviso que bloquea la herramienta; si ya, None."""
    if tool_context.state.get("id_estudiante"):
        return None
    return {"estado": "falta_registro",
            "mensaje": "El estudiante aun no se registro. Pide codigo, nombre y facultad y llama a registrar_estudiante."}


def _libres(area: str) -> dict:
    """Busca los horarios libres (sin dejar registro de consulta)."""
    libres = pd.read_csv(servicios)
    libres = libres[libres["disponible"] == "si"]
    if area.strip() != "":
        libres = libres[libres["nombre"].map(_norm) == _norm(area)]
    return {"horarios_libres": libres[["nombre", "profesional", "fecha_hora"]].to_dict("records")}


def _contar_consultas() -> pd.Series:
    """Cuenta las consultas por area; si el archivo no existe, esta vacio o mal formado, devuelve 0 consultas."""
    try:
        return pd.read_csv(consultas)["area"].value_counts()
    except (FileNotFoundError, pd.errors.EmptyDataError, KeyError):
        return pd.Series(dtype=int)


def _registrar_consulta(area: str, id_estudiante: str) -> None:
    """Guarda en consultas.csv que alguien consulto la disponibilidad de un area existente."""
    oficial = [n for n in pd.read_csv(servicios)["nombre"].unique() if _norm(n) == _norm(area)]
    if not oficial:
        print(f"[consulta NO registrada] area no reconocida: {area!r}")
        return
    nuevo = not consultas.exists() or consultas.stat().st_size == 0
    with open(consultas, "a", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        if nuevo:
            escritor.writerow(["fecha_hora", "id_estudiante", "area"])
        escritor.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), id_estudiante, oficial[0]])
    print(f"[consulta registrada] {oficial[0]}")


def ver_horarios_libres(area: str, tool_context: ToolContext) -> dict:
    """Lista los horarios libres de Bienestar. Si el estudiante pide un area concreta
    escribe ese nombre en area (sin tildes); si pide los servicios, las areas o la
    disponibilidad en general, deja area como cadena vacia. Cada consulta de un area
    concreta queda registrada para saber cual es el area mas consultada.
    Solo funciona si el estudiante ya se registro con registrar_estudiante."""
    bloqueo = _sin_registro(tool_context)
    if bloqueo:
        return bloqueo
    resultado = _libres(area)
    if area.strip() != "":
        _registrar_consulta(area, tool_context.state.get("id_estudiante"))
    return resultado


def registrar_estudiante(codigo: str, nombre: str, facultad: str, tool_context: ToolContext) -> dict:
    """Registra o identifica al estudiante que esta chateando. Es OBLIGATORIO antes de reservar
    una cita o ver sus citas. Se necesitan los tres datos: codigo, nombre y facultad (area de
    estudios, por ejemplo ingenieria). NUNCA inventes ni supongas un dato: si falta alguno,
    pideselo al estudiante antes de llamar a esta funcion. Si el codigo ya existe y el nombre
    coincide, simplemente lo identifica; si es un codigo nuevo, lo guarda en estudiantes.csv."""
    codigo, nombre, facultad = codigo.strip(), nombre.strip(), facultad.strip()
    faltan = [campo for campo, valor in (("codigo", codigo), ("nombre", nombre), ("facultad", facultad)) if valor == ""]
    if faltan:
        return {"estado": "faltan_datos", "faltan": faltan}

    tabla = pd.read_csv(estudiantes, dtype=str)
    existe = tabla[tabla["id_estudiante"].str.strip() == codigo]
    if not existe.empty:
        if existe.iloc[0]["nombre"].strip().lower() != nombre.lower():
            return {"estado": "codigo_ya_registrado_con_otro_nombre"}
        tool_context.state["id_estudiante"] = codigo
        return {"estado": "estudiante_identificado", "codigo": codigo,
                "nombre": existe.iloc[0]["nombre"], "facultad": existe.iloc[0]["facultad"]}

    tabla.loc[len(tabla)] = [codigo, nombre, facultad]
    tabla.to_csv(estudiantes, index=False)
    tool_context.state["id_estudiante"] = codigo
    return {"estado": "estudiante_registrado", "codigo": codigo, "nombre": nombre, "facultad": facultad}


def reservar_cita(area: str, fecha: str, hora: str, tool_context: ToolContext) -> dict:
    """Reserva para el estudiante un horario libre que YA existe en Bienestar.
    area: Psicologia, Tutoria o Nutricion (sin tildes).
    fecha: la fecha pedida en formato AAAA-MM-DD (convierte hoy, manana o un dia de la
    semana usando la fecha de hoy).
    hora: la hora pedida en 24 horas HH:MM (por ejemplo 15:00).
    Solo funciona si el estudiante ya se registro con registrar_estudiante."""
    bloqueo = _sin_registro(tool_context)
    if bloqueo:
        return bloqueo
    id_estudiante = tool_context.state.get("id_estudiante")
    tabla = pd.read_csv(servicios)
    coincide = (tabla["nombre"].map(_norm) == _norm(area)) \
        & (tabla["fecha_hora"] == f"{fecha} {hora}") & (tabla["disponible"] == "si")
    if not coincide.any():
        return {"estado": "horario_no_disponible", **_libres(area)}
    fila = tabla[coincide].iloc[0]
    tabla.loc[coincide, "disponible"] = "no"
    tabla.to_csv(servicios, index=False)

    lista = pd.read_csv(citas, dtype={"id_estudiante": str})
    numero = 1 if lista.empty else int(lista["id_cita"].max()) + 1
    lista.loc[len(lista)] = [numero, id_estudiante, fila["id_servicio"], fila["fecha_hora"], "Pendiente"]
    lista.to_csv(citas, index=False)
    return {"estado": "cita_reservada", "numero_cita": numero, "area": fila["nombre"], "fecha_hora": fila["fecha_hora"],
            "profesional": fila["profesional"],
            "situacion": "pendiente de aprobacion del equipo de Bienestar"}


def ver_mis_citas(tool_context: ToolContext) -> dict:
    """Devuelve las citas del estudiante registrado que esta chateando. Si todavia no se registro
    con registrar_estudiante, devuelve falta_registro."""
    bloqueo = _sin_registro(tool_context)
    if bloqueo:
        return bloqueo
    id_estudiante = tool_context.state.get("id_estudiante")
    todas = pd.read_csv(citas, dtype={"id_estudiante": str})
    todas = todas[todas["id_estudiante"] == id_estudiante].merge(
        pd.read_csv(servicios)[["id_servicio", "nombre", "profesional"]], on="id_servicio")
    return {"citas": todas[["id_cita", "nombre", "profesional", "fecha_hora", "estado"]].to_dict("records")}


def crear_grafico(datos: str, tipo: str, tool_context: ToolContext) -> dict:
    """Prepara los datos de un grafico que la pagina dibuja.
    datos: consultas_por_area (area mas consultada: cuantas veces los estudiantes consultaron
    la disponibilidad de cada area; solo salen las areas que fueron consultadas),
    citas_por_area (cuantas citas reservadas tiene cada area; NO sirve para el area mas
    consultada), citas_por_estado (citas Pendiente, Aprobada...), libres_por_area (horarios
    libres de cada area) u ocupados_por_area (horarios ya reservados de cada area).
    tipo: barras o torta. Solo funciona si el estudiante ya se registro con registrar_estudiante."""
    bloqueo = _sin_registro(tool_context)
    if bloqueo:
        return bloqueo
    tabla = pd.read_csv(servicios)
    tipo = "pie" if tipo.strip().lower() in ("torta", "pie") else "bar"
    if datos == "citas_por_estado":
        titulo, conteo = "Citas por estado", pd.read_csv(citas)["estado"].value_counts()
    elif datos == "consultas_por_area":
        titulo = "Areas mas consultadas"
        conteo = _contar_consultas()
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
    registrado = contexto.state.get("id_estudiante")
    hoy = datetime.now()
    manana = hoy + timedelta(days=1)
    return (
        "Eres el asistente de IA de Bienestar Universitario y conversas con los estudiantes en el chat "
        f"de la pagina web. Hoy es {DIAS[hoy.weekday()]} {hoy.date().isoformat()} y manana es "
        f"{DIAS[manana.weekday()]} {manana.date().isoformat()}. "
        "Las areas son: Psicologia, Tutoria y Nutricion. "
        "Solo se pueden reservar los horarios fijos que existen en Bienestar. "
        + (f"El estudiante ya esta registrado con el codigo {registrado}. " if registrado else
           "El estudiante todavia NO esta registrado y el registro es LO PRIMERO: aunque solo salude "
           "(hola, buenas, etc.) o pida otra cosa, NO le ofrezcas ni le listes horarios, servicios, citas ni "
           "graficos y no uses ninguna herramienta salvo registrar_estudiante. Saludalo en una frase y "
           "pidele su codigo, su nombre y su facultad (los tres; nunca los inventes ni los supongas). "
           "Cuando tengas los tres datos, llama a registrar_estudiante. Si su primer mensaje ya traia un "
           "pedido, recuerdalo y atiendelo solo despues de registrarlo. ")
        +
        "Si una funcion devuelve falta_registro o faltan_datos, pide al estudiante los datos que faltan "
        "(codigo, nombre y facultad) y no sigas hasta tenerlos. Si devuelve codigo_ya_registrado_con_otro_nombre, "
        "dile que ese codigo pertenece a otra persona y pidele que lo revise. "
        "Cuando el estudiante pida una cita, usa reservar_cita, una llamada por cada cita. "
        "Un mensaje que traiga area, fecha y hora es una reserva aunque no diga reservar, y puede venir "
        "copiado de la lista, por ejemplo: Psicologia 2026-11-10 15:00 - Dra. Ruiz. En ese caso llama a "
        "reservar_cita enseguida, sin pedir confirmacion e ignorando el nombre del profesional. "
        "Nunca digas que reservaste una cita si no recibiste el estado cita_reservada. "
        "Pasa la fecha como AAAA-MM-DD y la hora en 24 horas HH:MM; si falta alguno de los dos datos, "
        "pideselo al estudiante, salvo que diga cualquier horario o cualquier dia: entonces usa "
        "ver_horarios_libres con esa area y reserva con reservar_cita el primer horario libre, sin preguntar. Si el horario no esta disponible, explicalo en una frase y ofrece los "
        "horarios libres que devuelve la herramienta. "
        "Si el estudiante menciona un area concreta (por ejemplo: quiero consultar nutricion, que hay en "
        "psicologia, horarios de tutoria), SIEMPRE usa ver_horarios_libres con el nombre de esa area (sin tildes), "
        "aunque no diga horarios. Solo si pide los servicios o la disponibilidad en general, sin nombrar "
        "ningun area, usa ver_horarios_libres con area vacia y lista todas las areas con sus horarios libres, "
        "indicando las que no tienen. "
        "Si pregunta por sus citas o por lo que ya tiene reservado, usa ver_mis_citas. "
        "Si pregunta por los profesionales de un area, usa ver_horarios_libres con esa area y nombra "
        "los profesionales. "
        "Si pide un grafico o una estadistica, usa crear_grafico (para el area mas consultada usa "
        "consultas_por_area, que cuenta las consultas de disponibilidad; citas_por_area solo si pide "
        "las areas con mas citas reservadas) y di en una frase lo que muestra; "
        "si las etiquetas del grafico vienen vacias, di que todavia nadie ha consultado la disponibilidad de un area; "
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
    tools=[ver_horarios_libres, registrar_estudiante, reservar_cita, ver_mis_citas, crear_grafico],
)
