"""Prueba real del LLM y su telemetría (~8 llamadas chicas, cuesta mucho menos de un centavo).

    .venv/bin/python scripts/check_llm.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from typing import List
from pydantic import BaseModel
from llama_index.core.prompts import PromptTemplate
from src.openrouter_llm import OpenRouterLLM
from src.telemetry import Telemetry, stage, setup_logging, load_records
import pandas as pd; pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
setup_logging()
llm=OpenRouterLLM(telemetry=Telemetry("smoke"), cache=None, timeout=40, max_retries=1)
class T(BaseModel):
    source:str; relation:str; target:str
class G(BaseModel):
    triplets: List[T]
with stage("simple"): print(llm.complete("In one sentence, what is ReAct prompting?").text)
with stage("extraccion"):
    print(llm.structured_predict(G, PromptTemplate("Extract knowledge triplets from: {t}"), t="Reflexion improves on ReAct in ALFWorld by adding verbal self-reflection."))
async def check_endings():
    """Algunos proveedores descartan los últimos tokens sin avisar: el JSON queda sin cerrar."""
    async def one(i):
        text = (await llm.acomplete(f'Reply only with this JSON: {{"id": {i}, "note": "ends here."}}')).text
        return text.strip().endswith('}')
    with stage("finales"):
        good = sum(await asyncio.gather(*(one(i) for i in range(20))))
    print(f"respuestas completas: {good}/20", "" if good == 20 else "<- PROVEEDOR NO CONFIABLE")
asyncio.run(check_endings())
async def m():
    with stage("concurrente"):
        await asyncio.gather(*(llm.acomplete(f"Reply only with the number {i}") for i in range(5)))
    with stage("stream"):
        print("".join([r.delta async for r in await llm.astream_complete("Count from 1 to 5")]))
asyncio.run(m())
print(llm.telemetry.summary().T)
print(llm.telemetry.summary(by="provider")[["llamadas","costo_usd","latencia_p50_s"]])
print(llm.telemetry.path)
