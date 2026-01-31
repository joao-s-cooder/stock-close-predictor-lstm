import os
import logging
from dotenv import load_dotenv
from entrypoint.extract_data import DataExtractor

# Configuração de logs
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_pipeline():
    """
    Função principal para rodar o pipeline de extração de dados.
    Lê configurações do arquivo .env e executa a extração para cada ticker.
    """
    # Carrega variáveis de ambiente
    from pathlib import Path
    env_path = Path(__file__).resolve().parents[2] / 'config' / '.env'
    load_dotenv(dotenv_path=env_path)

    raw_path = os.getenv('RAW_LAYER_PATH', 'data/raw')
    start_date = os.getenv('START_DATE', '2018-01-01')
    tickers_str = os.getenv('TICKERS', '')
    
    if not tickers_str:
        logging.warning("Nenhum ticker encontrado na variável de ambiente TICKERS.")
        return

    tickers = [t.strip() for t in tickers_str.split(',') if t.strip()]

    logging.info(f"Iniciando pipeline de extração para {len(tickers)} ativos...")
    logging.info(f"Caminho da camada Raw: {raw_path}")
    logging.info(f"Data de início padrão: {start_date}")

    for ticker in tickers:
        try:
            logging.info(f"--- Processando {ticker} ---")
            extractor = DataExtractor(tickerSymbol=ticker, raw_layer_path=raw_path)
            extractor.get_updated_data(default_start_date=start_date)
        except Exception as e:
            logging.error(f"Falha ao processar {ticker}: {e}")

    logging.info("Pipeline de extração finalizado.")

if __name__ == "__main__":
    run_pipeline()
