from mcp.server.fastmcp import FastMCP
import requests
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

mcp = FastMCP("Weather MCP Server")

WEATHER_API_KEY = os.environ.get("WEATHER_API_KEY")

if not WEATHER_API_KEY:
    raise ValueError("WEATHER_API_KEY environment variable is not set")


@mcp.tool("get-weather")
def get_weather(city: str):
    url = f"https://api.weatherapi.com/v1/current.json"
    response = requests.get(
        url,
        params={
            "key": WEATHER_API_KEY,
            "q": city
        }
    )
    
    data = response.json()
        
    if response.status_code != 200:
        raise ValueError(f"Failed to get weather data: {response.text}")
    return {
        "city": data["location"]["name"],
        "temperature": data["current"]["temp_c"],
        "feels_like": data["current"]["feelslike_c"],
        "condition": data["current"]["condition"]["text"],
        "humidity": data["current"]["humidity"],
        "wind_speed": data["current"]["wind_kph"],
        "time": data["location"]["localtime"],
        "uv_index": data["current"]["uv"],
        "visibility": data["current"]["vis_km"]
    }
    
@mcp.tool("get-forecast")
def get_forecast(city: str):
    url = f"https://api.weatherapi.com/v1/forecast.json"
    response = requests.get(
        url,
        params={
            "key": WEATHER_API_KEY,
            "q": city,
            "days": 10,
            "aqi": "yes",
            "alerts": "yes"
        }
    )
    data = response.json()
    if response.status_code != 200:
        raise ValueError(f"Failed to get forecast data: {response.text}")
    return {
        "city": data["location"]["name"],
        "forecast": [
            {
                "date": day["date"],
                "condition": day["day"]["condition"]["text"],
                "max_temp": day["day"]["maxtemp_c"],
                "min_temp": day["day"]["mintemp_c"],
                "avg_temp": day["day"]["avgtemp_c"],
                "humidity": day["day"]["avghumidity"],
                "wind_speed": day["day"]["maxwind_kph"]
            }
            for day in data["forecast"]["forecastday"]
        ]
    }
    
if __name__ == "__main__":
    mcp.run()
