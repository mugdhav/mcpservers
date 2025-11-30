# 🎬 Local AI Media Scout - Implementation Plan
## Privacy-First Semantic Media Search MCP Server

**For MCP 1st Birthday Hackathon (Nov 14-30, 2025)**

---

## 📋 Project Overview

### Goal
Build a local MCP server that enables AI-powered semantic search of media files using natural language queries like:
- "ducks in lily pond"
- "my graduation ceremony"  
- "Nana cutting her 60th birthday cake"

### Key Features
- 🔒 **100% Privacy-First** - All processing on local machine
- 🤖 **AI-Powered Search** - CLIP model understands image content
- 📹 **Video Support** - Extracts and indexes video frames
- 🔌 **MCP Integration** - Works with Claude Desktop
- 🌐 **Dual Interface** - Web UI + MCP server in one

### Technical Stack
- **Gradio 6** - MCP server framework + Web UI
- **CLIP** (openai/clip-vit-base-patch32) - Semantic image understanding
- **FAISS** - Vector similarity search
- **OpenCV** - Video frame extraction
- **PyTorch** - ML framework

---

## 📁 Project Structure

```
C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\
├── media/                              # Your local media files
│   ├── images/
│   │   ├── birthday_cake.jpg
│   │   ├── family_vacation.png
│   │   └── sunset_beach.jpg
│   └── videos/
│       ├── birthday_party.mp4
│       └── graduation_ceremony.mov
├── models/                             # AI models cache (auto-created)
│   └── clip-vit-base-patch32/         # Downloaded by transformers
├── index/                              # Vector database (auto-created)
│   ├── media_index.faiss              # FAISS index file
│   ├── file_paths.json                # File path mappings
│   └── file_metadata.json             # File metadata
├── venv/                               # Python virtual environment
├── app.py                              # Main Gradio MCP server
├── ai_indexer.py                       # AI indexing logic
├── requirements.txt                    # Python dependencies
├── .env                                # Configuration
├── .gitignore                          # Git ignore file
└── README.md                           # Documentation
```

---

## 🚀 Phase 1: Environment Setup

### Step 1.1: Verify Python Installation
```bash
# Check Python version (need 3.9+)
python --version

# Should output: Python 3.9.x or higher
```

### Step 1.2: Create Virtual Environment
```bash
# Navigate to project directory
cd C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp

# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Verify activation (should show (venv) prefix in terminal)
```

### Step 1.3: Install Dependencies
```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install all required packages
pip install "gradio[mcp]>=5.28.0"
pip install transformers>=4.35.0
pip install torch>=2.0.0
pip install torchvision>=0.15.0
pip install pillow>=10.0.0
pip install opencv-python>=4.8.0
pip install faiss-cpu>=1.7.4
pip install python-dotenv>=1.0.0
```

**Expected Output:**
- All packages install successfully
- No errors
- Total download ~2-3 GB (PyTorch is large)

---

## 📄 Phase 2: Create Project Files

### File 1: `requirements.txt`

Create file at: `C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\requirements.txt`

```txt
gradio[mcp]>=5.28.0
transformers>=4.35.0
torch>=2.0.0
torchvision>=0.15.0
pillow>=10.0.0
opencv-python>=4.8.0
faiss-cpu>=1.7.4
python-dotenv>=1.0.0
```

---

### File 2: `.env`

Create file at: `C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\.env`

```bash
# Local media directory (your photos/videos)
MEDIA_DIR=C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\media

# Model cache directory (where CLIP model is stored)
TRANSFORMERS_CACHE=C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\models

# Index directory (where FAISS index is stored)
INDEX_DIR=C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\index
```

---

### File 3: `.gitignore`

Create file at: `C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\.gitignore`

```
# Virtual environment
venv/
env/

# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd

# Environment variables
.env

# Index files (generated)
index/
*.faiss
*.index

# Model cache (too large for git)
models/

# OS files
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/
*.swp
*.swo

# Logs
*.log
```

---

### File 4: `ai_indexer.py`

Create file at: `C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\ai_indexer.py`

```python
"""
Local AI-powered media indexing using CLIP
All processing happens on local machine - no cloud uploads

Author: For MCP 1st Birthday Hackathon
"""
import torch
from transformers import CLIPProcessor, CLIPModel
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
    Local AI indexer for media files using CLIP
    
    Features:
    - Indexes images and videos from local directory
    - Uses CLIP for semantic understanding
    - Stores embeddings in FAISS for fast search
    - All processing happens locally (privacy-first)
    """
    
    def __init__(self, 
                 media_dir: str,
                 index_dir: str = "index",
                 model_name: str = "openai/clip-vit-base-patch32"):
        """
        Initialize local AI indexer
        
        Args:
            media_dir: Path to local media directory
            index_dir: Where to store index files
            model_name: CLIP model to use (downloads to cache if not present)
        """
        self.media_dir = media_dir
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        
        # Setup device (use GPU if available, else CPU)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"🖥️  Using device: {self.device}")
        
        # Load CLIP model locally (downloads once, then cached)
        logger.info(f"📦 Loading CLIP model: {model_name}")
        logger.info("⏳ First run will download ~350MB model (cached for future use)")
        
        try:
            self.model = CLIPModel.from_pretrained(model_name).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            logger.info("✅ Model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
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
                logger.warning(f"⚠️  No frames in video: {video_path}")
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
            logger.info(f"  └─ Extracted {len(frames)} frames from {os.path.basename(video_path)}")
            return frames
            
        except Exception as e:
            logger.error(f"❌ Error extracting frames from {video_path}: {e}")
            return []
    
    def get_image_embedding(self, image: Image.Image) -> Optional[np.ndarray]:
        """
        Get CLIP embedding for image (computed locally)
        
        Args:
            image: PIL Image
            
        Returns:
            Numpy array embedding or None if error
        """
        try:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            return image_features.cpu().numpy().flatten()
        except Exception as e:
            logger.error(f"❌ Error getting embedding: {e}")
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
                logger.info(f"✅ Loaded index with {len(self.file_paths)} files")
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
                    logger.warning(f"⚠️  Cannot access {file}: {e}")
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
                            logger.info(f"  ✅ Indexed image: {file}")
                        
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
                                logger.info(f"  ✅ Indexed video: {file}")
                        
                except Exception as e:
                    logger.error(f"❌ Error processing {file}: {e}")
        
        if not embeddings:
            logger.warning("⚠️  No media files found to index!")
            logger.warning(f"    Check that {self.media_dir} contains images or videos")
            return
        
        # Create FAISS index
        logger.info("🔨 Building FAISS index...")
        embeddings_array = np.array(embeddings).astype('float32')
        dimension = embeddings_array.shape[1]
        
        # Use IndexFlatIP for cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embeddings_array)
        self.index.add(embeddings_array)
        
        # Save index locally
        self.save_index()
        logger.info(f"✅ Successfully indexed {len(self.file_paths)} files")
        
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
            logger.error("❌ Index not loaded! Run index_local_directory() first")
            return []
        
        try:
            logger.info(f"🔍 Searching for: '{query}'")
            
            # Get query embedding (computed locally)
            inputs = self.processor(text=[query], return_tensors="pt").to(self.device)
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
            
            query_embedding = text_features.cpu().numpy().astype('float32')
            faiss.normalize_L2(query_embedding)
            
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
            
            logger.info(f"  ✅ Found {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"❌ Search error: {e}")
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
            logger.error(f"❌ Error saving index: {e}")
    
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
            logger.error(f"❌ Error loading index: {e}")
            return False
```

---

### File 5: `app.py`

Create file at: `C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\app.py`

```python
"""
Local AI Media Scout - Privacy-First Semantic Media Search
MCP Server runs on your local machine

Features:
- Web UI for testing (http://localhost:7860)
- MCP server for Claude Desktop (http://localhost:7860/gradio_api/mcp/sse)
- All AI processing happens locally
- No data sent to cloud

For MCP 1st Birthday Hackathon
Track: Building MCP - Productivity
"""
import gradio as gr
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from ai_indexer import LocalMediaIndexer
import logging

# Load environment variables
load_dotenv()

# Configuration
MEDIA_DIR = os.getenv('MEDIA_DIR', 'media')
INDEX_DIR = os.getenv('INDEX_DIR', 'index')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Print startup banner
print("=" * 60)
print("🎬 Local AI Media Scout")
print("   Privacy-First Semantic Media Search")
print("=" * 60)
print(f"📁 Media Directory: {MEDIA_DIR}")
print(f"📊 Index Directory: {INDEX_DIR}")
print("=" * 60)

# Initialize local AI indexer
logger.info("🚀 Initializing Local AI Media Indexer...")

try:
    indexer = LocalMediaIndexer(
        media_dir=MEDIA_DIR,
        index_dir=INDEX_DIR
    )
    
    # Build/load index on startup
    indexer.index_local_directory(force_reindex=False)
    
except Exception as e:
    logger.error(f"❌ Failed to initialize indexer: {e}")
    raise

# ============================================================================
# MCP Tool Functions
# These functions are exposed as MCP tools to Claude Desktop
# ============================================================================

def semantic_search(query: str, media_type: str = "all", top_k: int = 5) -> str:
    """
    Search LOCAL media using natural language descriptions.
    All processing happens on your machine - no data leaves your computer.
    
    Args:
        query: Natural language search (e.g., "ducks in lily pond", "graduation ceremony")
        media_type: Filter by type - "image", "video", or "all"
        top_k: Number of results to return (1-20)
    
    Returns:
        JSON with ranked search results and similarity scores
    """
    try:
        if not query or not query.strip():
            return json.dumps({"error": "Query cannot be empty"}, indent=2)
        
        top_k = max(1, min(20, int(top_k)))
        
        # Perform semantic search (locally)
        logger.info(f"🔍 Searching for: '{query}'")
        results = indexer.search(query, top_k=top_k)
        
        # Filter by media type
        if media_type != "all":
            results = [r for r in results if r.get('media_type') == media_type]
        
        response = {
            "query": query,
            "media_type": media_type,
            "count": len(results),
            "results": results,
            "note": "All processing done locally on your machine"
        }
        
        return json.dumps(response, indent=2)
    
    except Exception as e:
        logger.error(f"❌ Search error: {e}")
        return json.dumps({"error": str(e)}, indent=2)

def get_media_details(file_path: str) -> str:
    """
    Get detailed information about a LOCAL media file.
    
    Args:
        file_path: Path to the local media file
    
    Returns:
        JSON with file details and metadata
    """
    try:
        if not os.path.exists(file_path):
            return json.dumps({"error": f"File not found: {file_path}"}, indent=2)
        
        stat = os.stat(file_path)
        ext = Path(file_path).suffix.lower()
        
        image_exts = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}
        video_exts = {'.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv'}
        
        media_type = "image" if ext in image_exts else "video" if ext in video_exts else "unknown"
        
        details = {
            "file_path": file_path,
            "file_name": os.path.basename(file_path),
            "media_type": media_type,
            "file_size_mb": round(stat.st_size / (1024*1024), 2),
            "extension": ext,
            "exists": True,
            "in_index": file_path in indexer.file_paths
        }
        
        return json.dumps(details, indent=2)
    
    except Exception as e:
        logger.error(f"❌ Error getting details: {e}")
        return json.dumps({"error": str(e)}, indent=2)

def reindex_media(force: bool = False) -> str:
    """
    Rebuild the LOCAL media index.
    Scans your media directory and re-indexes all files.
    
    Args:
        force: Force complete reindex even if index exists
    
    Returns:
        Status message
    """
    try:
        logger.info("🔄 Starting reindex...")
        indexer.index_local_directory(force_reindex=force)
        
        response = {
            "status": "success",
            "message": f"Reindexed {len(indexer.file_paths)} files",
            "media_directory": MEDIA_DIR,
            "index_directory": INDEX_DIR
        }
        
        return json.dumps(response, indent=2)
        
    except Exception as e:
        logger.error(f"❌ Reindex error: {e}")
        return json.dumps({"error": str(e)}, indent=2)

def get_index_stats() -> str:
    """
    Get statistics about the LOCAL media index.
    
    Returns:
        JSON with index statistics
    """
    try:
        image_count = sum(1 for fp in indexer.file_paths 
                         if indexer.file_metadata.get(fp, {}).get('type') == 'image')
        video_count = sum(1 for fp in indexer.file_paths 
                         if indexer.file_metadata.get(fp, {}).get('type') == 'video')
        
        total_size = sum(meta.get('size', 0) 
                        for meta in indexer.file_metadata.values())
        
        stats = {
            "total_files": len(indexer.file_paths),
            "images": image_count,
            "videos": video_count,
            "total_size_mb": round(total_size / (1024*1024), 2),
            "media_directory": MEDIA_DIR,
            "index_directory": INDEX_DIR,
            "model_device": indexer.device,
            "privacy_note": "All data processed locally - nothing sent to cloud"
        }
        
        return json.dumps(stats, indent=2)
    
    except Exception as e:
        logger.error(f"❌ Error getting stats: {e}")
        return json.dumps({"error": str(e)}, indent=2)

# ============================================================================
# Gradio Interface
# Creates both Web UI and MCP server
# ============================================================================

with gr.Blocks(
    title="Local AI Media Scout",
    theme=gr.themes.Soft(),
    css="""
    .privacy-banner {
        background: linear-gradient(90deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        text-align: center;
        font-weight: bold;
    }
    """
) as demo:
    # Privacy banner
    gr.HTML("""
    <div class="privacy-banner">
        🔒 100% Privacy-First: All AI processing happens on YOUR machine. No data leaves your computer.
    </div>
    """)
    
    # Header
    gr.Markdown("""
    # 🎬 Local AI Media Scout
    ### Privacy-First Semantic Media Search powered by CLIP
    
    **Search your LOCAL media using natural language:**
    - "ducks in lily pond" 
    - "graduation ceremony"
    - "birthday cake with candles"
    - "sunset at the beach"
    
    **MCP Tools Available:**
    - `semantic_search` - AI-powered local search
    - `get_media_details` - File information
    - `reindex_media` - Rebuild local index
    - `get_index_stats` - Index statistics
    """)
    
    # Tab 1: Semantic Search
    with gr.Tab("🔍 Semantic Search"):
        gr.Markdown(f"""
        ### Search your LOCAL media using natural language
        **Currently indexing:** `{MEDIA_DIR}`
        """)
        
        with gr.Row():
            search_query = gr.Textbox(
                label="What are you looking for?",
                placeholder="e.g., 'sunset at the beach', 'people celebrating', 'ducks in pond'",
                scale=3
            )
        
        with gr.Row():
            search_type = gr.Dropdown(
                choices=["all", "image", "video"],
                value="all",
                label="Media Type",
                scale=1
            )
            search_count = gr.Slider(
                minimum=1,
                maximum=20,
                value=5,
                step=1,
                label="Number of Results",
                scale=1
            )
        
        search_btn = gr.Button("🔍 Search Locally", variant="primary", size="lg")
        search_output = gr.JSON(label="Search Results")
        
        search_btn.click(
            fn=semantic_search,
            inputs=[search_query, search_type, search_count],
            outputs=search_output
        )
        
        gr.Examples(
            examples=[
                ["ducks in lily pond", "all", 5],
                ["graduation ceremony", "video", 3],
                ["birthday cake", "image", 5],
                ["sunset beach", "image", 5],
                ["family celebration", "all", 5],
            ],
            inputs=[search_query, search_type, search_count],
            label="Try these example searches"
        )
    
    # Tab 2: File Details
    with gr.Tab("📄 File Details"):
        gr.Markdown("Get details about a specific file in your LOCAL media library")
        
        file_path_input = gr.Textbox(
            label="File Path",
            placeholder=f"e.g., {MEDIA_DIR}\\images\\example.jpg"
        )
        details_btn = gr.Button("Get Details", variant="primary")
        details_output = gr.JSON(label="File Information")
        
        details_btn.click(
            fn=get_media_details,
            inputs=file_path_input,
            outputs=details_output
        )
    
    # Tab 3: Index Statistics
    with gr.Tab("📊 Index Stats"):
        gr.Markdown("View statistics about your LOCAL media index")
        
        stats_btn = gr.Button("📊 Get Statistics", variant="primary", size="lg")
        stats_output = gr.JSON(label="Index Statistics")
        
        stats_btn.click(
            fn=get_index_stats,
            outputs=stats_output
        )
    
    # Tab 4: Reindex
    with gr.Tab("🔄 Reindex"):
        gr.Markdown(f"""
        ### Rebuild LOCAL Media Index
        
        Scans `{MEDIA_DIR}` for new files and rebuilds the AI index.
        
        **When to reindex:**
        - After adding new media files
        - After deleting files
        - If search results seem outdated
        
        **Note:** Reindexing may take several minutes depending on number of files.
        """)
        
        force_reindex = gr.Checkbox(
            label="Force complete reindex (slower but thorough)",
            value=False
        )
        reindex_btn = gr.Button("🔄 Rebuild Local Index", variant="primary", size="lg")
        reindex_output = gr.JSON(label="Reindex Status")
        
        reindex_btn.click(
            fn=reindex_media,
            inputs=force_reindex,
            outputs=reindex_output
        )
    
    # Footer
    gr.Markdown(f"""
    ---
    **🔒 Privacy Guarantee:** 
    - All AI processing happens on YOUR computer
    - CLIP model runs locally (CPU/GPU)
    - No data sent to cloud services
    - Media files never leave your machine
    
    **Web UI:** `http://localhost:7860`  
    **MCP Endpoint:** `http://localhost:7860/gradio_api/mcp/sse`
    
    **Media Directory:** `{MEDIA_DIR}`  
    **Index Directory:** `{INDEX_DIR}`
    
    **For MCP 1st Birthday Hackathon** | Track: Building MCP - Productivity
    
    Built with: Gradio 6, CLIP (local), FAISS
    """)

# ============================================================================
# Launch Server
# Runs both Web UI and MCP server
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 Starting Local AI Media Scout")
    print("=" * 60)
    print("📱 Web UI: http://localhost:7860")
    print("🔌 MCP Endpoint: http://localhost:7860/gradio_api/mcp/sse")
    print("=" * 60)
    print("\n⌨️  Press Ctrl+C to stop\n")
    
    demo.launch(
        mcp_server=True,          # Enable MCP server
        server_name="127.0.0.1",  # localhost only for privacy
        server_port=7860,
        share=False,              # Never share publicly - local only
        show_error=True,
        quiet=False
    )
```

---

## ⚙️ Phase 3: Testing Locally

### Step 3.1: First Run (Build Index)

```bash
# Make sure virtual environment is activated
venv\Scripts\activate

# Run the application
python app.py
```

**What happens:**
1. CLIP model downloads (~350MB, one-time only)
2. Application scans `media/` directory
3. Processes each image/video
4. Builds FAISS index
5. Starts web server

**Expected Output:**
```
============================================================
🎬 Local AI Media Scout
   Privacy-First Semantic Media Search
============================================================
📁 Media Directory: C:\Users\lenovo\...\media
📊 Index Directory: C:\Users\lenovo\...\index
============================================================
🚀 Initializing Local AI Media Indexer...
🖥️  Using device: cpu
📦 Loading CLIP model: openai/clip-vit-base-patch32
⏳ First run will download ~350MB model...
✅ Model loaded successfully
🔨 Building new index from: C:\Users\lenovo\...\media
📸 Processing image: birthday_cake.jpg
  ✅ Indexed image: birthday_cake.jpg
📸 Processing image: family_vacation.png
  ✅ Indexed image: family_vacation.png
...
✅ Successfully indexed 5 files
============================================================
🚀 Starting Local AI Media Scout
============================================================
📱 Web UI: http://localhost:7860
🔌 MCP Endpoint: http://localhost:7860/gradio_api/mcp/sse
============================================================

Running on local URL:  http://127.0.0.1:7860
```

### Step 3.2: Test Web UI

1. **Open browser:** Navigate to `http://localhost:7860`
2. **Try search:** Enter "birthday cake" in search box
3. **View results:** Should see JSON with matching files
4. **Check stats:** Go to "Index Stats" tab, click "Get Statistics"

**Example Search Test:**
- Query: "birthday cake"
- Expected: Should find `birthday_cake.jpg` with high similarity score
- Query: "sunset beach"
- Expected: Should find `sunset_beach.jpg`

### Step 3.3: Verify MCP Schema

Open in browser: `http://localhost:7860/gradio_api/mcp/schema`

**Should see:**
```json
{
  "tools": [
    {
      "name": "semantic_search",
      "description": "Search LOCAL media using natural language...",
      ...
    },
    {
      "name": "get_media_details",
      ...
    },
    ...
  ]
}
```

---

## 🔌 Phase 4: Claude Desktop Integration

### Step 4.1: Configure Claude Desktop

**Location:** `%APPDATA%\Claude\claude_desktop_config.json`

**Full path:** `C:\Users\lenovo\AppData\Roaming\Claude\claude_desktop_config.json`

**Configuration:**
```json
{
  "mcpServers": {
    "local-media-scout": {
      "command": "python",
      "args": [
        "C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp\\app.py"
      ],
      "env": {
        "MEDIA_DIR": "C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp\\media",
        "INDEX_DIR": "C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp\\index",
        "PYTHONPATH": "C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp"
      }
    }
  }
}
```

**Important Notes:**
- Use double backslashes `\\` in Windows paths
- Adjust paths if your Python installation is different
- If using virtual environment, you may need to specify full path to Python:
  ```json
  "command": "C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp\\venv\\Scripts\\python.exe"
  ```

### Step 4.2: Restart Claude Desktop

1. Completely quit Claude Desktop (not just close window)
2. Reopen Claude Desktop
3. Look for MCP servers indicator

### Step 4.3: Test Integration

**In Claude Desktop, try these prompts:**

1. **Basic search:**
   ```
   Search my media for birthday cakes
   ```

2. **Specific query:**
   ```
   Find videos of graduation ceremonies
   ```

3. **Get stats:**
   ```
   Show me statistics about my media index
   ```

4. **File details:**
   ```
   Get details about media/images/sunset_beach.jpg
   ```

**Expected Behavior:**
- Claude should call the `semantic_search` tool
- You should see tool usage indicators
- Results should show matching files with similarity scores

---

## 📝 Phase 5: Documentation

### File 6: `README.md`

Create file at: `C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\README.md`

```markdown
# 🎬 Local AI Media Scout

**Privacy-First Semantic Media Search MCP Server**

[![MCP Hackathon](https://img.shields.io/badge/MCP-1st_Birthday-blue)](https://huggingface.co/MCP-1st-Birthday)
[![Track](https://img.shields.io/badge/Track-Building_MCP-green)]()
[![Privacy](https://img.shields.io/badge/Privacy-100%25_Local-brightgreen)]()

## 🎯 What It Does

Search your local media library using natural language - **completely offline and private**.

### Example Queries:
```
"ducks in lily pond"
"my graduation ceremony"  
"Nana cutting her 60th birthday cake"
"sunset at the beach"
```

### 🔒 Privacy Guarantee
- ✅ All AI processing on YOUR machine
- ✅ No cloud uploads
- ✅ Works offline
- ✅ Your data never leaves your computer

## 🚀 Features

1. **Semantic Search** - Understands image content, not just filenames
2. **Local AI** - CLIP model runs on your CPU/GPU
3. **Video Support** - Extracts and indexes video frames
4. **MCP Integration** - Works with Claude Desktop
5. **Privacy-First** - Zero cloud dependencies for processing

## 🛠️ Installation

### Requirements
- Python 3.9+
- 4GB+ RAM
- Windows/Mac/Linux

### Setup

```bash
# Navigate to project directory
cd C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp

# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Edit `.env` file:
```bash
MEDIA_DIR=C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\media
INDEX_DIR=C:\Users\lenovo\Codefiles\mcp-servers\media-search-mcp\index
```

### First Run

```bash
python app.py
```

First run downloads CLIP model (~350MB) - then cached locally.

## 🔗 Claude Desktop Integration

Add to `claude_desktop_config.json`:

**Location:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "local-media-scout": {
      "command": "python",
      "args": ["C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp\\app.py"],
      "env": {
        "MEDIA_DIR": "C:\\Users\\lenovo\\Codefiles\\mcp-servers\\media-search-mcp\\media"
      }
    }
  }
}
```

Restart Claude Desktop.

## 📖 Usage

### Via Web UI
```bash
python app.py
# Open http://localhost:7860
```

### Via Claude Desktop
```
"Search my media for graduation photos"
"Find videos of birthday parties"
"Show me sunset images"
```

## 🏆 MCP 1st Birthday Hackathon

**Track:** Building MCP - Productivity  
**Category:** `building-mcp-track-productivity`

**Why This Matters:**
- Makes media organization accessible without manual tagging
- Privacy-first approach - no data mining
- Works offline - perfect for sensitive content
- Real-world utility - everyone has media to organize

## 🛠️ Tech Stack

- **Gradio 6** - MCP server & UI
- **CLIP** - openai/clip-vit-base-patch32
- **FAISS** - Vector similarity search
- **OpenCV** - Video processing
- **PyTorch** - ML framework

## 📊 Performance

- **Indexing Speed:** ~2-5 images/sec (CPU), ~10-20 images/sec (GPU)
- **Search Speed:** <100ms for 1000 images
- **Model Size:** ~350MB (downloaded once)
- **RAM Usage:** ~1-2GB

## 🔧 Architecture

```
Local Machine
├── Media Directory (your files)
├── CLIP Model (cached locally)
├── FAISS Index (local database)
└── Gradio Server (localhost:7860)
    ├── Web UI (http://localhost:7860)
    └── MCP Server (http://localhost:7860/gradio_api/mcp/sse)
         ↓
    Claude Desktop
```

## 🐛 Troubleshooting

### Issue: CLIP model download fails
```bash
# Set proxy if needed
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port
```

### Issue: Out of memory
```bash
# Reduce batch size or use CPU-only
# In .env, add:
CUDA_VISIBLE_DEVICES=""
```

### Issue: Claude Desktop can't connect
- Verify config path is correct (use double backslashes on Windows)
- Check app.py is running
- Restart Claude Desktop completely

## 📝 License

MIT License - Free for personal and commercial use

## 🙏 Acknowledgments

Built for MCP 1st Birthday Hackathon  
Powered by Anthropic's MCP protocol  
AI models by OpenAI (CLIP)

## 📧 Contact

GitHub: [Your GitHub]  
Twitter: [Your Twitter]

---

**⭐ Star this repo if you find it useful!**
```

---

## 🎬 Phase 6: Demo Video (For Hackathon)

### Recording Checklist

**Software:** OBS Studio, Windows Game Bar, or Loom

**Script (1-5 minutes):**

1. **Intro (15 seconds)**
   - "Hi, I'm [name], and this is Local AI Media Scout"
   - "A privacy-first semantic search for your local media"

2. **Show the problem (20 seconds)**
   - "Finding photos by filename is tedious"
   - Show Windows Explorer with generic filenames like IMG_1234.jpg
   - "What if you could search by content instead?"

3. **Demo Web UI (1 minute)**
   - Open http://localhost:7860
   - Show search: "birthday cake"
   - Results appear with similarity scores
   - Show another search: "graduation ceremony"
   - "Notice it understands content, not filenames"

4. **Demo Claude Integration (1.5 minutes)**
   - Open Claude Desktop
   - Show MCP server connected
   - Ask: "Search my media for sunset beach photos"
   - Claude calls the tool
   - Results returned
   - "Claude can now search my private media collection"

5. **Privacy emphasis (30 seconds)**
   - Show project folder
   - "Everything runs locally"
   - "CLIP model cached on my machine"
   - "No cloud uploads, complete privacy"

6. **Outro (30 seconds)**
   - "Built for MCP 1st Birthday Hackathon"
   - "Track: Building MCP - Productivity"
   - "All code on GitHub [show link]"
   - "Thanks for watching!"

---

## 📤 Phase 7: Hackathon Submission

### Checklist Before Submission (Nov 30, 11:59 PM UTC)

**Code Repository:**
- [ ] GitHub repo created
- [ ] All code pushed
- [ ] README.md complete
- [ ] .env.example provided (not .env with real paths)
- [ ] Requirements.txt included

**Demo Space (Optional for Track 1):**
- [ ] Create simplified demo on HF Spaces (shows concept)
- [ ] Explain it runs locally in production
- [ ] Link to GitHub repo

**Documentation:**
- [ ] README has clear installation steps
- [ ] Usage examples provided
- [ ] Screenshots/GIFs included
- [ ] Architecture diagram included

**Hackathon Requirements:**
- [ ] Demo video recorded (1-5 min)
- [ ] Demo video uploaded (YouTube, Vimeo, or HF)
- [ ] Social media post published
- [ ] Social media link in README
- [ ] Joined MCP-1st-Birthday organization
- [ ] README has tag: `building-mcp-track-productivity`

**Testing:**
- [ ] Works on Windows (your machine)
- [ ] Web UI functional
- [ ] MCP integration tested with Claude Desktop
- [ ] All example searches work
- [ ] Reindex function works

---

## 🎯 Success Criteria

### MVP Complete When:
- ✅ Can index local media files (images + videos)
- ✅ CLIP semantic search works
- ✅ Web UI functional at localhost:7860
- ✅ MCP server accessible at /gradio_api/mcp/sse
- ✅ Claude Desktop can call tools
- ✅ All processing happens locally (no cloud)
- ✅ Demo video recorded
- ✅ Submitted to hackathon

---

## 💡 Tips for Implementation

### Order of Development:
1. ✅ Get `ai_indexer.py` working first (test with simple script)
2. ✅ Build basic `app.py` (web UI only)
3. ✅ Test web UI thoroughly
4. ✅ Enable MCP (`mcp_server=True`)
5. ✅ Test with Claude Desktop
6. ✅ Record demo
7. ✅ Submit

### Testing Strategy:
- Start with 2-3 media files only
- Verify indexing works
- Add more files gradually
- Test search with different queries

### Common Issues:
- **CLIP download fails:** Check internet connection, try VPN
- **Out of memory:** Reduce number of files, close other apps
- **Claude can't connect:** Check paths in config (double backslashes!)
- **Search returns nothing:** Check index was built, verify file paths

---

## 📊 Timeline

**Total Estimated Time: 6-8 hours**

| Phase | Task | Time |
|-------|------|------|
| 1 | Environment setup | 30 min |
| 2 | Create files | 1 hour |
| 3 | Local testing & debugging | 2-3 hours |
| 4 | Claude Desktop integration | 30 min |
| 5 | Documentation | 1 hour |
| 6 | Demo video | 1 hour |
| 7 | Hackathon submission | 30 min |

---

## 🚀 Next Steps

1. **Copy this plan to your project directory**
2. **Follow Phase 1: Environment Setup**
3. **Create all files from Phase 2**
4. **Run first test**
5. **Iterate and improve**

---

## ❓ Getting Help

If you encounter issues:

1. **Check logs** - App prints detailed logs
2. **Verify paths** - Ensure all paths in .env are correct
3. **Test components** - Test indexer separately from Gradio
4. **Discord** - Join MCP hackathon Discord for support

---

## 🏆 Hackathon Strategy

### For Maximum Impact:

**Technical Excellence:**
- Clean, well-documented code
- Actually works (most important!)
- Good error handling

**Presentation:**
- Clear demo video
- Emphasis on privacy angle
- Real use case shown

**Community Engagement:**
- Post on Twitter with #MCPHackathon
- Share on Reddit (r/privacy, r/selfhosted)
- Engage in Discord discussions

**Unique Selling Points:**
- Only privacy-first semantic search
- Works completely offline
- Real AI, not keyword matching
- Practical everyday utility

---

## 📄 License

MIT License - Free for personal and commercial use

---

**Good luck with your hackathon submission! 🎉**

---

*This plan created for MCP 1st Birthday Hackathon*  
*Track: Building MCP - Productivity*  
*Deadline: November 30, 2025, 11:59 PM UTC*
