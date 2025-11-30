"""
Local AI-powered media indexing using SigLIP
All processing happens on local machine - no cloud uploads

Optimized with SigLIP for better performance on Ryzen 5 CPU
Author: For MCP 1st Birthday Hackathon
"""
import torch
from transformers import AutoProcessor, AutoModel
from PIL import Image
import cv2
import numpy as np
import faiss
import json
import os
from pathlib import Path
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LocalMediaIndexer:
    """
    Local AI indexer for media files using SigLIP

    Features:
    - Indexes images and videos from local directory
    - Uses SigLIP for semantic understanding (2x faster than CLIP)
    - Stores embeddings in FAISS for fast search
    - All processing happens locally (privacy-first)
    """

    def __init__(self,
                 media_dir: str,
                 index_dir: str = "index",
                 model_name: str = "google/siglip-base-patch16-224"):
        """
        Initialize local AI indexer

        Args:
            media_dir: Path to local media directory
            index_dir: Where to store index files
            model_name: SigLIP model to use (downloads to cache if not present)
        """
        self.media_dir = media_dir
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)

        # Setup device (use GPU if available, else CPU)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Load SigLIP model locally (downloads once, then cached)
        logger.info(f"Loading SigLIP model: {model_name}")
        logger.info("First run will download ~150MB model (cached for future use)")
        logger.info("SigLIP is 2x faster than CLIP with better accuracy!")

        try:
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
            self.processor = AutoProcessor.from_pretrained(model_name)
            logger.info("[OK] Model loaded successfully")
        except Exception as e:
            logger.error(f"[ERROR] Error loading model: {e}")
            raise

        # Index components
        self.index = None
        self.file_paths = []
        self.file_metadata = {}

    def extract_video_frames(self, video_path: str, num_frames: int = 5) -> List[Image.Image]:
        """
        Extract key frames from local video file

        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract

        Returns:
            List of PIL Images
        """
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames == 0:
                logger.warning(f"[WARNING] No frames in video: {video_path}")
                return []

            # Extract frames evenly distributed across video
            frame_indices = np.linspace(0, total_frames-1, min(num_frames, total_frames), dtype=int)

            frames = []
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(frame_rgb))

            cap.release()
            logger.info(f"  Extracted {len(frames)} frames from {os.path.basename(video_path)}")
            return frames

        except Exception as e:
            logger.error(f"[ERROR] Error extracting frames from {video_path}: {e}")
            return []

    def get_image_embedding(self, image: Image.Image) -> Optional[np.ndarray]:
        """
        Get SigLIP embedding for image (computed locally)

        Args:
            image: PIL Image

        Returns:
            Numpy array embedding or None if error
        """
        try:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            # Normalize embeddings for cosine similarity
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            return image_features.cpu().numpy().flatten()
        except Exception as e:
            logger.error(f"[ERROR] Error getting embedding: {e}")
            return None

    def index_local_directory(self, force_reindex: bool = False):
        """
        Index all media files in local directory

        Args:
            force_reindex: If True, rebuild index even if it exists
        """
        index_path = os.path.join(self.index_dir, "media_index.faiss")
        paths_path = os.path.join(self.index_dir, "file_paths.json")
        metadata_path = os.path.join(self.index_dir, "file_metadata.json")

        # Try to load existing index
        if not force_reindex and os.path.exists(index_path):
            logger.info("📂 Loading existing index...")
            if self.load_index():
                logger.info(f"[OK] Loaded index with {len(self.file_paths)} files")
                return

        logger.info(f"🔨 Building new index from: {self.media_dir}")
        embeddings = []
        self.file_paths = []
        self.file_metadata = {}

        # Supported file extensions
        image_exts = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}
        video_exts = {'.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv'}

        # Walk through local directory
        file_count = 0
        for root, dirs, files in os.walk(self.media_dir):
            for file in sorted(files):
                file_path = os.path.join(root, file)
                ext = Path(file).suffix.lower()

                # Get file stats
                try:
                    stat = os.stat(file_path)
                    file_size = stat.st_size
                except Exception as e:
                    logger.warning(f"[WARNING] Cannot access {file}: {e}")
                    continue

                try:
                    if ext in image_exts:
                        # Process image
                        logger.info(f"📸 Processing image: {file}")
                        image = Image.open(file_path).convert('RGB')
                        embedding = self.get_image_embedding(image)

                        if embedding is not None:
                            embeddings.append(embedding)
                            self.file_paths.append(file_path)
                            self.file_metadata[file_path] = {
                                'type': 'image',
                                'size': file_size,
                                'name': file
                            }
                            file_count += 1
                            logger.info(f"  [OK] Indexed image: {file}")

                    elif ext in video_exts:
                        # Process video frames
                        logger.info(f"🎬 Processing video: {file}")
                        frames = self.extract_video_frames(file_path)

                        if frames:
                            # Use average of frame embeddings
                            frame_embeddings = []
                            for frame in frames:
                                emb = self.get_image_embedding(frame)
                                if emb is not None:
                                    frame_embeddings.append(emb)

                            if frame_embeddings:
                                avg_embedding = np.mean(frame_embeddings, axis=0)
                                embeddings.append(avg_embedding)
                                self.file_paths.append(file_path)
                                self.file_metadata[file_path] = {
                                    'type': 'video',
                                    'size': file_size,
                                    'name': file,
                                    'frames_indexed': len(frames)
                                }
                                file_count += 1
                                logger.info(f"  [OK] Indexed video: {file}")

                except Exception as e:
                    logger.error(f"[ERROR] Error processing {file}: {e}")

        if not embeddings:
            logger.warning("[WARNING] No media files found to index!")
            logger.warning(f"    Check that {self.media_dir} contains images or videos")
            return

        # Create FAISS index
        logger.info("🔨 Building FAISS index...")
        embeddings_array = np.array(embeddings).astype('float32')
        dimension = embeddings_array.shape[1]

        # Use IndexFlatIP for cosine similarity (embeddings already normalized)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings_array)

        # Save index locally
        self.save_index()
        logger.info(f"[OK] Successfully indexed {len(self.file_paths)} files")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search using natural language (processed locally)

        Args:
            query: Natural language search query
            top_k: Number of results to return

        Returns:
            List of results with file paths and similarity scores
        """
        if self.index is None:
            logger.error("[ERROR] Index not loaded! Run index_local_directory() first")
            return []

        try:
            logger.info(f"🔍 Searching for: '{query}'")

            # Get query embedding (computed locally)
            inputs = self.processor(text=[query], return_tensors="pt").to(self.device)
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)

            # Normalize for cosine similarity
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            query_embedding = text_features.cpu().numpy().astype('float32')

            # Search locally
            top_k = min(top_k, len(self.file_paths))
            scores, indices = self.index.search(query_embedding, top_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.file_paths):
                    file_path = self.file_paths[idx]
                    metadata = self.file_metadata.get(file_path, {})

                    results.append({
                        'file_path': file_path,
                        'file_name': os.path.basename(file_path),
                        'similarity_score': float(score),
                        'media_type': metadata.get('type', 'unknown'),
                        'file_size_mb': round(metadata.get('size', 0) / (1024*1024), 2)
                    })

            logger.info(f"  [OK] Found {len(results)} results")
            return results

        except Exception as e:
            logger.error(f"[ERROR] Search error: {e}")
            return []

    def save_index(self):
        """Save index to local disk"""
        try:
            index_path = os.path.join(self.index_dir, "media_index.faiss")
            paths_path = os.path.join(self.index_dir, "file_paths.json")
            metadata_path = os.path.join(self.index_dir, "file_metadata.json")

            faiss.write_index(self.index, index_path)

            with open(paths_path, "w", encoding='utf-8') as f:
                json.dump(self.file_paths, f, indent=2, ensure_ascii=False)

            with open(metadata_path, "w", encoding='utf-8') as f:
                json.dump(self.file_metadata, f, indent=2, ensure_ascii=False)

            logger.info(f"💾 Index saved to {self.index_dir}")

        except Exception as e:
            logger.error(f"[ERROR] Error saving index: {e}")

    def load_index(self) -> bool:
        """Load index from local disk"""
        try:
            index_path = os.path.join(self.index_dir, "media_index.faiss")
            paths_path = os.path.join(self.index_dir, "file_paths.json")
            metadata_path = os.path.join(self.index_dir, "file_metadata.json")

            if os.path.exists(index_path) and os.path.exists(paths_path):
                self.index = faiss.read_index(index_path)

                with open(paths_path, "r", encoding='utf-8') as f:
                    self.file_paths = json.load(f)

                if os.path.exists(metadata_path):
                    with open(metadata_path, "r", encoding='utf-8') as f:
                        self.file_metadata = json.load(f)

                return True

            return False

        except Exception as e:
            logger.error(f"[ERROR] Error loading index: {e}")
            return False
