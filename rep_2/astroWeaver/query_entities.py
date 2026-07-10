import argparse
import logging
import json
import time
import sys
import os
import requests
import chromadb
from typing import List, Dict, Any, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("query_service.log", encoding='utf-8')
    ]
)
logger = logging.getLogger("query_service")

# --- Standalone Embedding Client ---
class StandaloneEmbeddingClient:
    """
    Standalone client for interacting with the remote embedding model service via HTTP API.
    """
    def __init__(self, api_base_url: str, request_timeout: int = 60, max_retries: int = 3):
        if not api_base_url.endswith('/'):
            api_base_url += '/'
        self.api_base_url = api_base_url
        self.api_url = f"{api_base_url}embeddings"
        self.timeout = request_timeout
        self.max_retries = max_retries

        logger.info(f"Initializing EmbeddingClient for API endpoint: {self.api_url}")

    def _check_service_health(self):
        try:
            response = requests.get(self.api_base_url, timeout=5)
            if response.status_code == 200:
                logger.info("Embedding service seems to be running.")
                return True
            else:
                logger.warning(f"Embedding service might be down. Health check returned status: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            logger.error(f"Could not connect to embedding service at {self.api_url}. Error: {e}")
            return False

    def encode(self, texts: List[str]) -> Optional[List[List[float]]]:
        """
        Get embeddings for a list of texts.
        """
        payload = {"texts": texts}
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(self.api_url, json=payload, timeout=self.timeout)
                response.raise_for_status()

                data = response.json()
                if "embeddings" in data and isinstance(data["embeddings"], list):
                    return data["embeddings"]
                else:
                    logger.error(f"Invalid response format from embedding API: {data}")
                    return None

            except requests.exceptions.RequestException as e:
                logger.warning(f"Embedding API request failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    logger.error("Max retries reached for embedding API request.")
                    return None
        return None

# --- Standalone Custom Embedding Function for ChromaDB ---
class StandaloneCustomEmbeddingFunction:
    """
    Wraps the StandaloneEmbeddingClient into a ChromaDB-compatible EmbeddingFunction.
    """
    def __init__(self, client: StandaloneEmbeddingClient):
        self._client = client
    
    def name(self) -> str:
        return "custom_embedding_function"

    def __call__(self, input: List[str]) -> List[List[float]]:
        if not input:
            return []
        
        # Batch processing to avoid memory issues/timeouts
        max_batch_size = 32
        if len(input) > max_batch_size:
            all_embeddings = []
            for i in range(0, len(input), max_batch_size):
                batch = input[i:i + max_batch_size]
                batch_embeddings = self._process_batch(batch)
                if batch_embeddings:
                    all_embeddings.extend(batch_embeddings)
                else:
                    # If a batch fails, we might have to abort or return zeros/empty
                    # Here we raise to stop execution as data integrity is compromised
                    raise ValueError(f"Failed to get embeddings for batch starting at index {i}")
            return all_embeddings
        else:
            embeddings = self._process_batch(input)
            if embeddings is None:
                 raise ValueError("Failed to get embeddings from the remote API.")
            return embeddings
    
    def _process_batch(self, batch):
        return self._client.encode(batch)

# --- Main Service Class ---
class EntityQueryService:
    def __init__(self, 
                 vector_db_path: str = "data/vectordb", 
                 embedding_api_url: str = "http://210.40.16.205:32704",
                 collection_name: str = "entities"):
        
        self.vector_db_path = vector_db_path
        self.embedding_api_url = embedding_api_url
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        
    def initialize(self):
        """Initialize ChromaDB client and collection."""
        try:
            # Initialize Embedding Client
            embedding_client = StandaloneEmbeddingClient(api_base_url=self.embedding_api_url)
            embedding_fn = StandaloneCustomEmbeddingFunction(embedding_client)
            
            # Initialize ChromaDB
            # Set allow_reset to True to avoid issues, though we won't reset here
            os.environ['ALLOW_RESET'] = 'TRUE'
            from chromadb import Settings
            
            self.client = chromadb.PersistentClient(
                path=self.vector_db_path, 
                settings=Settings(allow_reset=True)
            )
            
            # Get collection
            self.collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=embedding_fn
            )
            logger.info(f"EntityQueryService initialized. Using collection: '{self.collection_name}' at '{self.vector_db_path}'")
            
        except Exception as e:
            logger.error(f"Failed to initialize EntityQueryService: {e}")
            raise

    def query_similar_entities(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query for similar entities.
        """
        if not self.collection:
            self.initialize()
            
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                include=['metadatas', 'distances']
            )
            
            formatted_results = []
            if not results or 'ids' not in results or not results['ids']:
                return []

            # results['ids'] is a list of lists (one list per query)
            ids = results['ids'][0]
            metadatas = results['metadatas'][0]
            distances = results['distances'][0]

            for j in range(len(ids)):
                formatted_results.append({
                    "id": ids[j],
                    "metadata": metadatas[j],
                    "score": 1.0 - distances[j] if distances[j] is not None else 0.0
                })
            
            return formatted_results

        except Exception as e:
            logger.error(f"Error querying similar entities: {e}")
            return []

def main():
    parser = argparse.ArgumentParser(description='Query similar entities from Vector DB (Standalone)')
    parser.add_argument('query', help='The entity name or description to query')
    parser.add_argument('--top-k', type=int, default=5, help='Number of results to return')
    parser.add_argument('--db-path', default='data/vectordb', help='Path to Vector DB')
    parser.add_argument('--api-url', default='http://210.40.16.205:32704', help='Embedding API URL')
    parser.add_argument('--collection', default='entities', help='Collection name')
    
    args = parser.parse_args()
    
    try:
        service = EntityQueryService(
            vector_db_path=args.db_path,
            embedding_api_url=args.api_url,
            collection_name=args.collection
        )
        
        results = service.query_similar_entities(args.query, args.top_k)
        
        print(f"\nResults for query '{args.query}':")
        if not results:
            print("No similar entities found.")
        else:
            for i, res in enumerate(results, 1):
                print(f"{i}. ID: {res.get('id', 'N/A')}, Score: {res.get('score', 0):.4f}")
                print(f"   Metadata: {res.get('metadata', {})}")
                print("-" * 50)
                
    except Exception as e:
        print(f"Error during execution: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
