import asyncio
import aiohttp
import logging
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns
from enum import Enum
import sqlite3
from sqlite3 import Error
import httpx
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
from pydantic import BaseModel
import aiosqlite
from contextlib import asynccontextmanager
import warnings
warnings.filterwarnings('ignore')

# Configuração de logging profissional
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s',
    handlers=[
        logging.FileHandler('traffic_monitor.log', encoding='utf-8'),
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            'traffic_monitor_rotating.log',
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger('MacapaTrafficEnterprise')

# Configurações
class TrafficConfig:
    """Configurações do sistema de monitoramento"""
    DATABASE_PATH = "macapa_traffic.db"
    UPDATE_INTERVAL = 300  # 5 minutos
    MAX_RETRIES = 3
    RETRY_DELAY = 2
    API_TIMEOUT = 10
    
    # APIs (em produção, usar variáveis de ambiente)
    GOOGLE_MAPS_API_KEY = "SUA_CHAVE_GOOGLE"
    HERE_API_KEY = "SUA_CHAVE_HERE"
    OPENWEATHER_API_KEY = "SUA_CHAVE_WEATHER"
    
    # Coordenadas de Macapá
    MACAPA_BOUNDS = {
        'north': 0.10, 'south': -0.10,
        'east': -51.00, 'west': -51.20
    }

class EventType(Enum):
    CONGESTION = "congestion"
    ACCIDENT = "accident"
    POLICE = "police"
    ROAD_CLOSURE = "road_closure"
    CONSTRUCTION = "construction"
    HAZARD = "hazard"
    EVENT = "event"

class SeverityLevel(Enum):
    LOW = 1
    MODERATE = 2
    HIGH = 3
    SEVERE = 4
    CRITICAL = 5

@dataclass
class TrafficEvent:
    event_id: str
    event_type: EventType
    location: Tuple[float, float]
    severity: SeverityLevel
    description: str
    source: str
    confidence: float
    start_time: datetime
    end_time: Optional[datetime] = None
    affected_roads: List[str] = None
    verified: bool = False

class TrafficData(BaseModel):
    events: List[Dict[str, Any]]
    statistics: Dict[str, Any]
    timestamp: datetime
    weather: Dict[str, Any]

class DatabaseManager:
    """Gerenciador profissional de banco de dados"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Inicializa o banco de dados com tabelas"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Tabela de eventos
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS traffic_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT,
                    latitude REAL,
                    longitude REAL,
                    severity INTEGER,
                    description TEXT,
                    source TEXT,
                    confidence REAL,
                    start_time DATETIME,
                    end_time DATETIME,
                    affected_roads TEXT,
                    verified BOOLEAN,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Tabela de estatísticas
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS traffic_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    total_events INTEGER,
                    congestion_count INTEGER,
                    accident_count INTEGER,
                    police_count INTEGER,
                    avg_severity REAL,
                    weather_condition TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Tabela de configurações
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_config (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    description TEXT,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Banco de dados inicializado com sucesso")
            
        except Error as e:
            logger.error(f"Erro ao inicializar banco de dados: {e}")
    
    async def save_event(self, event: TrafficEvent):
        """Salva evento no banco de dados"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute('''
                    INSERT OR REPLACE INTO traffic_events 
                    (event_id, event_type, latitude, longitude, severity, description, 
                     source, confidence, start_time, end_time, affected_roads, verified, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    event.event_id,
                    event.event_type.value,
                    event.location[0],
                    event.location[1],
                    event.severity.value,
                    event.description,
                    event.source,
                    event.confidence,
                    event.start_time.isoformat(),
                    event.end_time.isoformat() if event.end_time else None,
                    json.dumps(event.affected_roads) if event.affected_roads else None,
                    event.verified,
                    datetime.now().isoformat()
                ))
                await db.commit()
                
        except Error as e:
            logger.error(f"Erro ao salvar evento: {e}")
    
    async def get_recent_events(self, hours: int = 24) -> List[TrafficEvent]:
        """Recupera eventos recentes"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute('''
                    SELECT * FROM traffic_events 
                    WHERE start_time >= datetime('now', ?)
                    ORDER BY start_time DESC
                ''', (f'-{hours} hours',))
                
                rows = await cursor.fetchall()
                events = []
                for row in rows:
                    events.append(TrafficEvent(
                        event_id=row[0],
                        event_type=EventType(row[1]),
                        location=(row[2], row[3]),
                        severity=SeverityLevel(row[4]),
                        description=row[5],
                        source=row[6],
                        confidence=row[7],
                        start_time=datetime.fromisoformat(row[8]),
                        end_time=datetime.fromisoformat(row[9]) if row[9] else None,
                        affected_roads=json.loads(row[10]) if row[10] else None,
                        verified=bool(row[11])
                    ))
                return events
                
        except Error as e:
            logger.error(f"Erro ao recuperar eventos: {e}")
            return []

class APIClient:
    """Cliente para APIs de tráfego"""
    
    def __init__(self):
        self.session = None
        self.config = TrafficConfig()
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.session.close()
    
    async def fetch_google_traffic(self) -> Optional[Dict]:
        """Busca dados do Google Maps Traffic"""
        try:
            url = "https://maps.googleapis.com/maps/api/traffic/json"
            params = {
                'key': self.config.GOOGLE_MAPS_API_KEY,
                'bounds': f"{self.config.MACAPA_BOUNDS['south']},{self.config.MACAPA_BOUNDS['west']}|{self.config.MACAPA_BOUNDS['north']},{self.config.MACAPA_BOUNDS['east']}"
            }
            
            async with self.session.get(url, params=params, timeout=self.config.API_TIMEOUT) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.warning(f"Google API status: {response.status}")
                    return None
                    
        except Exception as e:
            logger.error(f"Erro Google Traffic API: {e}")
            return None
    
    async def fetch_here_traffic(self) -> Optional[Dict]:
        """Busca dados da HERE Traffic API"""
        try:
            url = "https://traffic.ls.hereapi.com/traffic/6.2/flow.json"
            params = {
                'apiKey': self.config.HERE_API_KEY,
                'bbox': f"{self.config.MACAPA_BOUNDS['south']},{self.config.MACAPA_BOUNDS['west']},{self.config.MACAPA_BOUNDS['north']},{self.config.MACAPA_BOUNDS['east']}",
                'responseattributes': 'sh,fc'
            }
            
            async with self.session.get(url, params=params, timeout=self.config.API_TIMEOUT) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.warning(f"HERE API status: {response.status}")
                    return None
                    
        except Exception as e:
            logger.error(f"Erro HERE Traffic API: {e}")
            return None
    
    async def fetch_weather_data(self) -> Optional[Dict]:
        """Busca dados meteorológicos"""
        try:
            url = "http://api.openweathermap.org/data/2.5/weather"
            params = {
                'q': 'Macapá,BR',
                'appid': self.config.OPENWEATHER_API_KEY,
                'units': 'metric',
                'lang': 'pt'
            }
            
            async with self.session.get(url, params=params, timeout=self.config.API_TIMEOUT) as response:
                if response.status == 200:
                    data = await response.json()
                    return {
                        'temperature': data['main']['temp'],
                        'condition': data['weather'][0]['description'],
                        'humidity': data['main']['humidity'],
                        'visibility': data.get('visibility', 10000) / 1000,
                        'wind_speed': data['wind']['speed']
                    }
                else:
                    logger.warning("Weather API não disponível")
                    return None
                    
        except Exception as e:
            logger.error(f"Erro Weather API: {e}")
            return None

class TrafficAnalyzer:
    """Sistema profissional de análise de tráfego"""
    
    def __init__(self):
        self.config = TrafficConfig()
        self.db = DatabaseManager(self.config.DATABASE_PATH)
        self.events: List[TrafficEvent] = []
        self.last_update = datetime.now()
    
    async def collect_data(self):
        """Coleta dados de múltiplas fontes"""
        logger.info("Iniciando coleta de dados de tráfego...")
        
        async with APIClient() as api_client:
            tasks = [
                api_client.fetch_google_traffic(),
                api_client.fetch_here_traffic(),
                api_client.fetch_weather_data()
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            google_data, here_data, weather_data = results
            
            # Processar dados
            await self.process_data(google_data, here_data, weather_data)
    
    async def process_data(self, google_data: Optional[Dict], here_data: Optional[Dict], weather_data: Optional[Dict]):
        """Processa e analisa os dados coletados"""
        try:
            # Processar dados do Google
            if google_data and 'snappedPoints' in google_data:
                await self.process_google_data(google_data)
            
            # Processar dados da HERE
            if here_data and 'RWS' in here_data:
                await self.process_here_data(here_data)
            
            # Atualizar estatísticas
            await self.update_statistics(weather_data)
            
            logger.info(f"Processamento concluído. Eventos: {len(self.events)}")
            
        except Exception as e:
            logger.error(f"Erro no processamento: {e}")
    
    async def process_google_data(self, data: Dict):
        """Processa dados do Google Maps"""
        # Implementação real de parsing dos dados do Google
        # Esta é uma versão simplificada para demonstração
        pass
    
    async def process_here_data(self, data: Dict):
        """Processa dados da HERE API"""
        # Implementação real de parsing dos dados da HERE
        pass
    
    async def update_statistics(self, weather_data: Optional[Dict]):
        """Atualiza estatísticas no banco de dados"""
        try:
            stats = {
                'timestamp': datetime.now(),
                'total_events': len(self.events),
                'congestion_count': sum(1 for e in self.events if e.event_type == EventType.CONGESTION),
                'accident_count': sum(1 for e in self.events if e.event_type == EventType.ACCIDENT),
                'police_count': sum(1 for e in self.events if e.event_type == EventType.POLICE),
                'avg_severity': np.mean([e.severity.value for e in self.events]) if self.events else 0,
                'weather_condition': weather_data['condition'] if weather_data else 'unknown'
            }
            
            async with aiosqlite.connect(self.config.DATABASE_PATH) as db:
                await db.execute('''
                    INSERT INTO traffic_stats 
                    (timestamp, total_events, congestion_count, accident_count, police_count, avg_severity, weather_condition)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    stats['timestamp'].isoformat(),
                    stats['total_events'],
                    stats['congestion_count'],
                    stats['accident_count'],
                    stats['police_count'],
                    stats['avg_severity'],
                    stats['weather_condition']
                ))
                await db.commit()
                
        except Exception as e:
            logger.error(f"Erro ao atualizar estatísticas: {e}")
    
    def generate_analytics_report(self) -> Dict:
        """Gera relatório analítico completo"""
        try:
            # Análise de tendências
            congestion_trend = self.analyze_congestion_trends()
            accident_hotspots = self.identify_accident_hotspots()
            peak_hours = self.identify_peak_hours()
            
            return {
                'timestamp': datetime.now().isoformat(),
                'summary': {
                    'total_events': len(self.events),
                    'active_events': sum(1 for e in self.events if not e.end_time),
                    'avg_severity': np.mean([e.severity.value for e in self.events]) if self.events else 0
                },
                'trends': congestion_trend,
                'hotspots': accident_hotspots,
                'peak_hours': peak_hours,
                'recommendations': self.generate_recommendations()
            }
            
        except Exception as e:
            logger.error(f"Erro ao gerar relatório: {e}")
            return {}
    
    def analyze_congestion_trends(self) -> Dict:
        """Analisa tendências de congestionamento"""
        # Implementação de análise de tendências
        return {}
    
    def identify_accident_hotspots(self) -> List[Dict]:
        """Identifica pontos críticos de acidentes"""
        # Implementação de análise de hotspots
        return []
    
    def identify_peak_hours(self) -> Dict:
        """Identifica horários de pico"""
        # Implementação de análise temporal
        return {}
    
    def generate_recommendations(self) -> List[str]:
        """Gera recomendações baseadas na análise"""
        recommendations = []
        
        if len(self.events) > 10:
            recommendations.append("Alto volume de incidentes - considere rotas alternativas")
        
        severe_events = [e for e in self.events if e.severity.value >= 4]
        if severe_events:
            recommendations.append("Eventos severos detectados - evite áreas críticas")
        
        return recommendations

# API Web com FastAPI
app = FastAPI(title="Macapá Traffic Monitor", version="1.0.0")
templates = Jinja2Templates(directory="templates")

# Variáveis globais
traffic_analyzer = TrafficAnalyzer()

@app.on_event("startup")
async def startup_event():
    """Inicializa o sistema na startup"""
    asyncio.create_task(continuous_monitoring())

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Dashboard principal"""
    return """
    <html>
        <head>
            <title>Macapá Traffic Monitor</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .dashboard { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
                .card { background: #f5f5f5; padding: 20px; border-radius: 8px; }
            </style>
        </head>
        <body>
            <h1>🚦 Macapá Traffic Monitor</h1>
            <div class="dashboard">
                <div class="card">
                    <h2>Estatísticas em Tempo Real</h2>
                    <p>Monitoramento ativo do tráfego de Macapá</p>
                </div>
                <div class="card">
                    <h2>API Endpoints</h2>
                    <ul>
                        <li><a href="/api/events">/api/events</a> - Eventos recentes</li>
                        <li><a href="/api/stats">/api/stats</a> - Estatísticas</li>
                        <li><a href="/api/analytics">/api/analytics</a> - Análises</li>
                    </ul>
                </div>
            </div>
        </body>
    </html>
    """

@app.get("/api/events")
async def get_events(hours: int = 24):
    """Retorna eventos recentes"""
    events = await traffic_analyzer.db.get_recent_events(hours)
    return JSONResponse(content=[e.__dict__ for e in events])

@app.get("/api/stats")
async def get_stats():
    """Retorna estatísticas do tráfego"""
    try:
        async with aiosqlite.connect(TrafficConfig.DATABASE_PATH) as db:
            cursor = await db.execute('''
                SELECT * FROM traffic_stats 
                ORDER BY timestamp DESC 
                LIMIT 1
            ''')
            row = await cursor.fetchone()
            
            if row:
                return {
                    'timestamp': row[1],
                    'total_events': row[2],
                    'congestion_count': row[3],
                    'accident_count': row[4],
                    'police_count': row[5],
                    'avg_severity': row[6],
                    'weather_condition': row[7]
                }
            else:
                return {"message": "No statistics available"}
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/analytics")
async def get_analytics():
    """Retorna análise completa"""
    report = traffic_analyzer.generate_analytics_report()
    return JSONResponse(content=report)

async def continuous_monitoring():
    """Monitoramento contínuo em background"""
    while True:
        try:
            await traffic_analyzer.collect_data()
            await asyncio.sleep(TrafficConfig.UPDATE_INTERVAL)
        except Exception as e:
            logger.error(f"Erro no monitoramento contínuo: {e}")
            await asyncio.sleep(60)  # Espera 1 minuto antes de retentar

if __name__ == "__main__":
    # Inicializar sistema
    logger.info("Iniciando Sistema de Monitoramento de Tráfego de Macapá")
    
    # Iniciar servidor web
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        reload=True
    )