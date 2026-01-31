import yfinance as yf
import pandas as pd
from pathlib import Path 
from datetime import date, timedelta, datetime
import logging

# Configuração básica do logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DataExtractor:
    """
    Classe para extrair e atualizar incrementalmente dados de ações do Yahoo Finance,
    armazenando-os localmente na camada 'raw'.
    """
    
    def __init__(self, tickerSymbol: str, raw_layer_path: str = 'data/raw'):
        """
        Inicializa o extrator.

        Args:
            tickerSymbol (str): O símbolo da ação (ex: "PETR4.SA").
            raw_layer_path (str): O caminho para o diretório onde os dados brutos
                                  serão armazenados.
        """
        self.tickerSymbol = tickerSymbol
        self.raw_layer_path = Path(raw_layer_path)
        
        # Define o nome do arquivo padronizado
        self.file_path = self.raw_layer_path / f"{self.tickerSymbol}.parquet"

    def _fetch_data_from_yf(self, start_date: str, end_date: str) -> pd.DataFrame | None:
        """Função privada para buscar dados da API yfinance."""
        logging.info(f"Buscando dados da API para {self.tickerSymbol} de {start_date} até {end_date}...")
        try:
            data = yf.download(self.tickerSymbol, start=start_date, end=end_date)
            
            if data.empty:
                logging.warning(f"Nenhum dado novo encontrado para {self.tickerSymbol} no período.")
                return None
            
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)

            data.columns.name = None
            data.index.name = 'Date'
            data.index = data.index.date
            data.index.name = 'Date'

            return data
        
        except Exception as e:
            logging.error(f"Erro ao extrair dados da API para {self.tickerSymbol}: {e}")
            return None

    def _load_local_data(self) -> pd.DataFrame | None:
        """Função privada para carregar dados do arquivo local."""
        logging.info(f"Carregando dados locais de {self.file_path}")
        try:
            data = pd.read_parquet(self.file_path)

            if not isinstance(data.index, pd.DatetimeIndex):
                if 'Date' in data.columns:
                     data['Date'] = pd.to_datetime(data['Date'])
                     data.set_index('Date', inplace=True)
                else:
                    data.index = pd.to_datetime(data.index)
            data.index = data.index.date
            data.index.name = 'Date'
            return data
        except FileNotFoundError:
            logging.warning("Arquivo local não encontrado. Será criado um novo.")
            return None
        except pd.errors.EmptyDataError:
             logging.warning(f"Arquivo local {self.file_path} está vazio.")
             return None
        except Exception as e:
            logging.error(f"Erro ao ler o arquivo local {self.file_path}: {e}")
            return None

    def _save_local_data(self, data: pd.DataFrame):
        """Função privada para salvar dados no arquivo local."""
        logging.info(f"Salvando dados em {self.file_path}...")
        try:
            self.raw_layer_path.mkdir(parents=True, exist_ok=True)
            
            data.to_parquet(self.file_path, index=True)
            logging.info(f"Sucesso! {len(data)} linhas totais salvas em {self.file_path}")
            
        except Exception as e:
            logging.error(f"Erro ao salvar o arquivo {self.file_path}: {e}")

    def get_updated_data(self, default_start_date: str = '2018-01-01') -> pd.DataFrame | None:
        """
        Orquestrador principal.
        Verifica dados locais, busca novos dados e retorna o dataframe completo.
        
        Args:
            default_start_date (str): A data para começar a busca se nenhum
                                      arquivo local existir.
        
        Returns:
            pd.DataFrame | None: O dataframe completo e atualizado, ou None se falhar.
        """
        old_data = None
        start_date_for_fetch = datetime.strptime(default_start_date, '%Y-%m-%d').date()
        
        # 1. Verifica se o arquivo já existe
        if self.file_path.exists():
            old_data = self._load_local_data()
            
            if old_data is not None and not old_data.empty:
                # 2. Se existe, pega a última data e define a nova data de início
                last_date_local = old_data.index.max()
                logging.info(f"Última data local encontrada: {last_date_local}")
                
                # A nova busca começa no dia SEGUINTE ao último que temos
                start_date_for_fetch = last_date_local + timedelta(days=1)
            else:
                logging.warning("Arquivo local encontrado, mas vazio ou inválido. Baixando histórico completo.")
                old_data = None 
        
        # 3. Define a data final da busca como "ontem" (ou "hoje")
        end_date_for_fetch = date.today()

        # 4. Verifica se a data de início é anterior à data de fim
        # Se start_date_for_fetch for hoje, significa que os dados de ontem já estão lá.
        if start_date_for_fetch >= end_date_for_fetch:
            logging.info(f"Os dados locais já estão atualizados até {old_data.index.max()}. Nenhuma busca necessária.")
            return old_data # Retorna os dados antigos que já estão completos

        # 5. Busca os dados novos
        new_data = self._fetch_data_from_yf(start_date_for_fetch, end_date_for_fetch)

        # 6. Combina os dados
        if new_data is None or new_data.empty:
            if old_data is None:
                logging.error("Nenhum dado local e nenhum dado novo baixado. Encerrando.")
                return None
            logging.info("Nenhum dado novo foi baixado. Retornando dados locais.")
            return old_data

        if old_data is None:
            logging.info("Nenhum dado local encontrado. Usando apenas dados baixados.")
            final_data = new_data
        else:
            logging.info(f"Combinando {len(old_data)} registros antigos com {len(new_data)} novos.")
            final_data = pd.concat([old_data, new_data])
            final_data = final_data[~final_data.index.duplicated(keep='last')]

        # 7. Salva a versão combinada e final
        self._save_local_data(final_data)
        
        return final_data
