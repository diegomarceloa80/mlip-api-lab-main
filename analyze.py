import json
import os
from typing import Any, Dict
from litellm import completion
from dotenv import load_dotenv

# Carga las variables desde el archivo .env para proteger tus credenciales
load_dotenv()

# Sugerencia del lab: Llama 3.3 70b a través de Groq
MODEL = "groq/llama-3.3-70b-versatile"

def get_itinerary(destination: str) -> Dict[str, Any]:
    """
    Realiza una llamada a un LLM usando LiteLLM para obtener un 
    itinerario de viaje estructurado en JSON.
    """
    
    # 1. Seguridad: Obtenemos la llave del entorno, NO del código
    # Asegúrate de tener GROQ_API_KEY en tu archivo .env
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        return {"error": "API Key no encontrada. Revisa tu archivo .env"}

    # 2. Definición del Prompt (Instrucciones para la IA)
    # Pedimos explícitamente el formato que requiere el entregable
    prompt = f"""
    Genera un itinerario de viaje para {destination}. 
    Responde exclusivamente en formato JSON con esta estructura exacta:
    {{
        "destination": "{destination}",
        "price_range": "descripción del costo",
        "ideal_visit_times": ["mes1", "mes2"],
        "top_attractions": ["atracción 1", "atracción 2", "atracción 3"]
    }}
    """

    try:
        # 3. Llamada al modelo con LiteLLM
        # Usamos response_format para forzar que el modelo entregue un JSON válido
        response = completion(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            api_key=api_key,
            response_format={ "type": "json_object" } 
        )

        # 4. Procesamiento de la respuesta
        # Extraemos el texto (string) y lo convertimos a un diccionario de Python
        content = response.choices[0].message.content
        data = json.loads(content)

        return data

    except Exception as e:
        # Manejo básico de errores para evitar que la API colapse
        return {"error": f"Error al llamar al LLM: {str(e)}"}