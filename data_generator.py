"""
Mock Database and Data Generator for Transfer Learning
====================================================
This module creates a mock database with sample images and metadata
for testing the transfer learning pipeline.
"""

import numpy as np
import pandas as pd
import sqlite3
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MockImageDatabase:
    """Mock database for generating synthetic image datasets"""
    
    def __init__(self, db_path: str = "image_database.db"):
        self.db_path = db_path
        self.conn = None
        self.setup_database()
    
    def setup_database(self):
        """Initialize the SQLite database"""
        self.conn = sqlite3.connect(self.db_path)
        cursor = self.conn.cursor()
        
        # Create images table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE NOT NULL,
                category TEXT NOT NULL,
                subcategory TEXT,
                width INTEGER,
                height INTEGER,
                channels INTEGER,
                file_size INTEGER,
                created_date TEXT,
                tags TEXT,
                description TEXT,
                quality_score REAL,
                is_augmented BOOLEAN DEFAULT 0
            )
        ''')
        
        # Create categories table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                color_scheme TEXT,
                pattern_type TEXT
            )
        ''')
        
        # Create metadata table for additional info
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS metadata (
                image_id INTEGER,
                key TEXT,
                value TEXT,
                FOREIGN KEY (image_id) REFERENCES images (id)
            )
        ''')
        
        self.conn.commit()
        logger.info(f"Database initialized at {self.db_path}")
    
    def add_category(self, name: str, description: str, color_scheme: str, pattern_type: str):
        """Add a new category to the database"""
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO categories (name, description, color_scheme, pattern_type)
            VALUES (?, ?, ?, ?)
        ''', (name, description, color_scheme, pattern_type))
        self.conn.commit()
    
    def generate_synthetic_image(self, 
                               category: str, 
                               size: Tuple[int, int] = (224, 224),
                               pattern_type: str = "geometric") -> np.ndarray:
        """Generate a synthetic image based on category and pattern type"""
        
        # Create base image
        img = Image.new('RGB', size, color='white')
        draw = ImageDraw.Draw(img)
        
        # Define color schemes for different categories
        color_schemes = {
            'animals': [(255, 165, 0), (139, 69, 19), (160, 82, 45)],  # Orange, brown tones
            'vehicles': [(70, 130, 180), (105, 105, 105), (169, 169, 169)],  # Blue, gray tones
            'nature': [(34, 139, 34), (107, 142, 35), (154, 205, 50)],  # Green tones
            'buildings': [(128, 128, 128), (105, 105, 105), (169, 169, 169)],  # Gray tones
            'food': [(255, 99, 71), (255, 165, 0), (255, 215, 0)]  # Red, orange, yellow
        }
        
        colors = color_schemes.get(category, [(random.randint(0, 255), 
                                             random.randint(0, 255), 
                                             random.randint(0, 255)) for _ in range(3)])
        
        if pattern_type == "geometric":
            # Generate geometric patterns
            for _ in range(random.randint(5, 15)):
                color = random.choice(colors)
                shape_type = random.choice(['rectangle', 'circle', 'triangle'])
                
                if shape_type == 'rectangle':
                    x1, y1 = random.randint(0, size[0]//2), random.randint(0, size[1]//2)
                    x2, y2 = x1 + random.randint(20, 100), y1 + random.randint(20, 100)
                    draw.rectangle([x1, y1, x2, y2], fill=color, outline=None)
                
                elif shape_type == 'circle':
                    x, y = random.randint(0, size[0]), random.randint(0, size[1])
                    r = random.randint(10, 50)
                    draw.ellipse([x-r, y-r, x+r, y+r], fill=color, outline=None)
                
                elif shape_type == 'triangle':
                    points = [(random.randint(0, size[0]), random.randint(0, size[1])) for _ in range(3)]
                    draw.polygon(points, fill=color, outline=None)
        
        elif pattern_type == "texture":
            # Generate texture-like patterns
            for x in range(0, size[0], 10):
                for y in range(0, size[1], 10):
                    if random.random() > 0.5:
                        color = random.choice(colors)
                        draw.rectangle([x, y, x+8, y+8], fill=color)
        
        elif pattern_type == "gradient":
            # Generate gradient patterns
            for y in range(size[1]):
                ratio = y / size[1]
                color1, color2 = random.sample(colors, 2)
                r = int(color1[0] * (1-ratio) + color2[0] * ratio)
                g = int(color1[1] * (1-ratio) + color2[1] * ratio)
                b = int(color1[2] * (1-ratio) + color2[2] * ratio)
                draw.line([(0, y), (size[0], y)], fill=(r, g, b))
        
        # Convert to numpy array
        return np.array(img)
    
    def add_image(self, 
                  filename: str,
                  category: str,
                  image_array: np.ndarray,
                  subcategory: Optional[str] = None,
                  tags: Optional[List[str]] = None,
                  description: Optional[str] = None) -> int:
        """Add an image record to the database"""
        
        cursor = self.conn.cursor()
        
        # Calculate image properties
        height, width = image_array.shape[:2]
        channels = image_array.shape[2] if len(image_array.shape) > 2 else 1
        file_size = image_array.nbytes
        quality_score = random.uniform(0.7, 1.0)  # Mock quality score
        
        # Insert image record
        cursor.execute('''
            INSERT INTO images (
                filename, category, subcategory, width, height, channels,
                file_size, created_date, tags, description, quality_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), ?, ?, ?)
        ''', (
            filename, category, subcategory, width, height, channels,
            file_size, json.dumps(tags) if tags else None, description, quality_score
        ))
        
        image_id = cursor.lastrowid
        self.conn.commit()
        
        return image_id
    
    def generate_dataset(self, 
                        categories: Dict[str, int],
                        output_dir: str = "mock_dataset",
                        image_size: Tuple[int, int] = (224, 224)) -> pd.DataFrame:
        """
        Generate a complete dataset with images and metadata
        
        Args:
            categories: Dict mapping category names to number of samples
            output_dir: Directory to save images
            image_size: Size of generated images
            
        Returns:
            DataFrame with image metadata
        """
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Setup categories in database
        category_configs = {
            'animals': {
                'description': 'Various animal images',
                'color_scheme': 'warm',
                'pattern_type': 'organic'
            },
            'vehicles': {
                'description': 'Cars, trucks, and other vehicles',
                'color_scheme': 'cool',
                'pattern_type': 'geometric'
            },
            'nature': {
                'description': 'Natural landscapes and scenes',
                'color_scheme': 'green',
                'pattern_type': 'texture'
            },
            'buildings': {
                'description': 'Architecture and structures',
                'color_scheme': 'neutral',
                'pattern_type': 'geometric'
            },
            'food': {
                'description': 'Various food items',
                'color_scheme': 'warm',
                'pattern_type': 'texture'
            }
        }
        
        for cat_name, config in category_configs.items():
            if cat_name in categories:
                self.add_category(cat_name, **config)
        
        # Generate images
        image_records = []
        
        for category, num_samples in categories.items():
            category_dir = Path(output_dir) / category
            category_dir.mkdir(exist_ok=True)
            
            pattern_types = ['geometric', 'texture', 'gradient']
            
            for i in range(num_samples):
                # Generate image
                pattern_type = random.choice(pattern_types)
                image_array = self.generate_synthetic_image(
                    category=category,
                    size=image_size,
                    pattern_type=pattern_type
                )
                
                # Save image
                filename = f"{category}_{i:04d}.png"
                filepath = category_dir / filename
                
                img_pil = Image.fromarray(image_array.astype('uint8'))
                img_pil.save(filepath)
                
                # Add to database
                tags = [category, pattern_type, f"size_{image_size[0]}x{image_size[1]}"]
                description = f"Synthetic {category} image with {pattern_type} pattern"
                
                image_id = self.add_image(
                    filename=str(filepath),
                    category=category,
                    image_array=image_array,
                    tags=tags,
                    description=description
                )
                
                # Store record for DataFrame
                image_records.append({
                    'id': image_id,
                    'filename': str(filepath),
                    'category': category,
                    'pattern_type': pattern_type,
                    'width': image_size[0],
                    'height': image_size[1],
                    'file_size': image_array.nbytes,
                    'tags': tags
                })
        
        # Create DataFrame
        df = pd.DataFrame(image_records)
        
        # Save metadata
        metadata_path = Path(output_dir) / "metadata.csv"
        df.to_csv(metadata_path, index=False)
        
        logger.info(f"Generated {len(df)} images across {len(categories)} categories")
        logger.info(f"Dataset saved to {output_dir}")
        logger.info(f"Metadata saved to {metadata_path}")
        
        return df
    
    def get_category_stats(self) -> pd.DataFrame:
        """Get statistics about categories in the database"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT 
                category,
                COUNT(*) as image_count,
                AVG(quality_score) as avg_quality,
                AVG(file_size) as avg_file_size,
                MIN(created_date) as first_created,
                MAX(created_date) as last_created
            FROM images 
            GROUP BY category
            ORDER BY image_count DESC
        ''')
        
        columns = ['category', 'image_count', 'avg_quality', 'avg_file_size', 
                  'first_created', 'last_created']
        return pd.DataFrame(cursor.fetchall(), columns=columns)
    
    def search_images(self, 
                     category: Optional[str] = None,
                     min_quality: float = 0.0,
                     tags: Optional[List[str]] = None) -> pd.DataFrame:
        """Search images based on criteria"""
        
        query = "SELECT * FROM images WHERE 1=1"
        params = []
        
        if category:
            query += " AND category = ?"
            params.append(category)
        
        if min_quality > 0:
            query += " AND quality_score >= ?"
            params.append(min_quality)
        
        if tags:
            for tag in tags:
                query += " AND tags LIKE ?"
                params.append(f"%{tag}%")
        
        cursor = self.conn.cursor()
        cursor.execute(query, params)
        
        columns = [description[0] for description in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=columns)
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
    
    def __del__(self):
        """Cleanup on deletion"""
        self.close()


def create_balanced_dataset(output_dir: str = "balanced_dataset", 
                          samples_per_class: int = 500) -> Dict:
    """Create a balanced dataset for binary classification"""
    
    db = MockImageDatabase()
    
    # Define two distinct categories for binary classification
    categories = {
        'geometric_patterns': samples_per_class,
        'organic_textures': samples_per_class
    }
    
    # Generate dataset
    df = db.generate_dataset(categories, output_dir)
    
    # Create train/val/test splits
    train_dir = Path(output_dir) / "train"
    val_dir = Path(output_dir) / "val"
    test_dir = Path(output_dir) / "test"
    
    for split_dir in [train_dir, val_dir, test_dir]:
        split_dir.mkdir(exist_ok=True)
        for category in categories.keys():
            (split_dir / category).mkdir(exist_ok=True)
    
    # Split data (70% train, 15% val, 15% test)
    for category in categories.keys():
        category_files = list((Path(output_dir) / category).glob("*.png"))
        random.shuffle(category_files)
        
        n_train = int(0.7 * len(category_files))
        n_val = int(0.15 * len(category_files))
        
        train_files = category_files[:n_train]
        val_files = category_files[n_train:n_train + n_val]
        test_files = category_files[n_train + n_val:]
        
        # Move files to appropriate directories
        for files, target_dir in [(train_files, train_dir), 
                                 (val_files, val_dir), 
                                 (test_files, test_dir)]:
            for file_path in files:
                target_path = target_dir / category / file_path.name
                file_path.rename(target_path)
    
    # Remove original category directories
    for category in categories.keys():
        category_path = Path(output_dir) / category
        if category_path.exists():
            category_path.rmdir()
    
    stats = db.get_category_stats()
    db.close()
    
    return {
        'dataset_path': output_dir,
        'categories': list(categories.keys()),
        'total_samples': sum(categories.values()),
        'stats': stats,
        'splits': {
            'train': len(train_files) * len(categories),
            'val': len(val_files) * len(categories),
            'test': len(test_files) * len(categories)
        }
    }


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    print("Creating mock database and generating dataset...")
    
    # Create balanced dataset for binary classification
    dataset_info = create_balanced_dataset(
        output_dir="mock_dataset",
        samples_per_class=200
    )
    
    print("\nDataset Information:")
    print(f"Dataset path: {dataset_info['dataset_path']}")
    print(f"Categories: {dataset_info['categories']}")
    print(f"Total samples: {dataset_info['total_samples']}")
    print(f"Data splits: {dataset_info['splits']}")
    
    print("\nCategory Statistics:")
    print(dataset_info['stats'])
    
    print("\nMock database and dataset created successfully!")
