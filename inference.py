import tensorflow as tf
import pickle
import numpy as np
import json
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer, Embedding, Dense, LayerNormalization, GlobalAveragePooling1D
from typing import List, Dict, Any, Optional

# ===== MODEL CLASSES (MUST MATCH TRAINING) =====
class MultiHeadAttention(Layer):
    def __init__(self, embed_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads

        self.q = Dense(embed_dim)
        self.k = Dense(embed_dim)
        self.v = Dense(embed_dim)
        self.combine = Dense(embed_dim)

    def split_heads(self, x, batch):
        x = tf.reshape(x, (batch, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0,2,1,3])

    def call(self, inputs):
        q, k, v = inputs
        batch = tf.shape(q)[0]

        q = self.split_heads(self.q(q), batch)
        k = self.split_heads(self.k(k), batch)
        v = self.split_heads(self.v(v), batch)

        score = tf.matmul(q, k, transpose_b=True)
        score /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
        weights = tf.nn.softmax(score)

        attn = tf.matmul(weights, v)
        attn = tf.transpose(attn, perm=[0,2,1,3])

        concat = tf.reshape(attn, (batch, -1, self.embed_dim))
        return self.combine(concat)

class TransformerBlock(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
        super().__init__(**kwargs)
        self.att = MultiHeadAttention(embed_dim, num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim)
        ])
        self.ln1 = LayerNormalization()
        self.ln2 = LayerNormalization()

    def call(self, x):
        x = self.ln1(x + self.att([x, x, x]))
        return self.ln2(x + self.ffn(x))

class TokenAndPositionEmbedding(Layer):
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token = Embedding(vocab_size, embed_dim)
        self.pos = Embedding(maxlen, embed_dim)

    def call(self, x):
        positions = tf.range(0, tf.shape(x)[-1])
        return self.token(x) + self.pos(positions)

class PropertyRecommender:
    def __init__(self, model_path="model.h5", tokenizer_path="tokenizer.pkl", data_path="listing.json"):
        self.seq_len = 50
        self.properties = []
        self.tokenizer = None
        self.model = None
        
        # Load data
        self.load_data(data_path)
        
        # Load model and tokenizer
        self.load_model(model_path, tokenizer_path)
        
    def load_data(self, data_path):
        """Load property data from JSON"""
        try:
            with open(data_path, 'r') as f:
                self.properties = json.load(f)
            print(f"✅ Loaded {len(self.properties)} properties from {data_path}")
        except FileNotFoundError:
            print(f"⚠️ {data_path} not found, using sample data")
            self.properties = self._create_sample_data()
    
    def _create_sample_data(self):
        """Create sample data if no JSON file exists"""
        return [
            {
                "id": 1,
                "title": "3BHK Apartment in Sector 150, Noida",
                "description": "Spacious 3BHK with modern amenities in Sector 150, Noida",
                "city": "Noida",
                "locality": "Sector 150",
                "bhk": 3,
                "price_lakh": 55.0,
                "area_sqft": 1350,
                "builder": "ATS Group",
                "possession_status": "Ready to Move",
                "amenities": ["Swimming Pool", "Gym", "Club House"]
            }
        ]
    
    def load_model(self, model_path, tokenizer_path):
        """Load trained model and tokenizer"""
        try:
            # Load tokenizer
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            print(f"✅ Loaded tokenizer from {tokenizer_path}")
            
            # Load model with custom objects
            self.model = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    "MultiHeadAttention": MultiHeadAttention,
                    "TransformerBlock": TransformerBlock,
                    "TokenAndPositionEmbedding": TokenAndPositionEmbedding
                },
                compile=False
            )
            print(f"✅ Loaded model from {model_path}")
            
        except Exception as e:
            print(f"⚠️ Error loading model: {e}")
            self.model = None
            self.tokenizer = None
    
    def generate_text(self, seed_text, next_words=20):
        """Generate text using the trained transformer model"""
        if self.model is None or self.tokenizer is None:
            return seed_text + " (Model not loaded)"
        
        try:
            for _ in range(next_words):
                token_list = self.tokenizer.texts_to_sequences([seed_text])[0]
                token_list = pad_sequences([token_list], maxlen=self.seq_len, padding='pre')
                
                pred = self.model.predict(token_list, verbose=0)
                index = np.argmax(pred)
                
                for word, i in self.tokenizer.word_index.items():
                    if i == index:
                        seed_text += " " + word
                        break
            
            return seed_text
        except Exception as e:
            return f"Error generating text: {str(e)}"
    
    def extract_property_intent(self, query: str) -> Dict[str, Any]:
        """Extract property-related intent from query"""
        query_lower = query.lower()
        
        intent = {
            'city': None,
            'bhk': None,
            'min_price': None,
            'max_price': None,
            'property_type': None,
            'possession_status': None,
            'keywords': []
        }
        
        # Extract city
        cities = ['noida', 'greater noida', 'gurugram', 'greater noida west']
        for city in cities:
            if city in query_lower:
                intent['city'] = city.title()
                break
        
        # Extract BHK
        bhk_match = re.search(r'(\d+)\s*bhk', query_lower)
        if bhk_match:
            intent['bhk'] = int(bhk_match.group(1))
        
        # Extract price
        price_match = re.search(r'(?:under|below|less than|max|maximum)\s*(\d+)\s*(?:lakh|crore)', query_lower)
        if price_match:
            value = float(price_match.group(1))
            if 'crore' in price_match.group(2):
                intent['max_price'] = value * 100
            else:
                intent['max_price'] = value
        
        # Extract property type
        prop_types = ['apartment', 'villa', 'plot', 'penthouse', 'builder floor']
        for ptype in prop_types:
            if ptype in query_lower:
                intent['property_type'] = ptype.title()
                break
        
        # Extract possession status
        if 'ready to move' in query_lower:
            intent['possession_status'] = 'Ready to Move'
        elif 'under construction' in query_lower:
            intent['possession_status'] = 'Under Construction'
        
        return intent
    
    def search_properties(self, intent: Dict[str, Any]) -> List[Dict]:
        """Search properties based on intent"""
        results = []
        
        for prop in self.properties:
            score = 0
            reasons = []
            
            # City match
            if intent.get('city') and prop.get('city') == intent['city']:
                score += 3
                reasons.append(f"{intent['city']} location")
            
            # BHK match
            if intent.get('bhk'):
                if prop.get('bhk') == intent['bhk']:
                    score += 2
                    reasons.append(f"{intent['bhk']}BHK match")
                elif prop.get('bhk', 0) >= intent['bhk']:
                    score += 1
            
            # Price match
            if intent.get('max_price') and prop.get('price_lakh', 0) <= intent['max_price']:
                score += 2
                reasons.append(f"Within ₹{intent['max_price']}L budget")
            
            # Property type match
            if intent.get('property_type'):
                if prop.get('property_type', '').lower() == intent['property_type'].lower():
                    score += 2
                    reasons.append(f"{intent['property_type']} type")
            
            # Possession status match
            if intent.get('possession_status'):
                if prop.get('possession_status') == intent['possession_status']:
                    score += 1
                    reasons.append(f"{intent['possession_status']}")
            
            # Add score
            if score > 0:
                prop_copy = prop.copy()
                prop_copy['score'] = score
                prop_copy['reasons'] = reasons[:3]
                results.append(prop_copy)
        
        # Sort by score
        results.sort(key=lambda x: x.get('score', 0), reverse=True)
        return results[:5]
    
    def get_recommendations(self, query: str) -> Dict[str, Any]:
        """Get recommendations and generated response"""
        # Extract intent
        intent = self.extract_property_intent(query)
        
        # Search properties
        matches = self.search_properties(intent)
        
        # Generate response using transformer model
        if matches:
            # Use first match to generate more context
            context = f"{matches[0]['title']} with {matches[0]['bhk']} BHK at ₹{matches[0]['price_lakh']}L"
            generated = self.generate_text(context, 15)
        else:
            generated = self.generate_text(query, 20)
        
        return {
            'intent': intent,
            'matches': matches,
            'generated_response': generated,
            'count': len(matches)
        }

# Singleton instance
recommender = None

def get_recommender():
    global recommender
    if recommender is None:
        recommender = PropertyRecommender()
    return recommender

# Test function
if __name__ == "__main__":
    rec = get_recommender()
    
    test_queries = [
        "3BHK under 60 lakh in Greater Noida",
        "Luxury villa in Gurugram",
        "Affordable 2BHK apartment"
    ]
    
    for query in test_queries:
        print(f"\n📝 Query: {query}")
        result = rec.get_recommendations(query)
        print(f"🎯 Matches: {result['count']}")
        for match in result['matches'][:3]:
            print(f"  • {match['title']} - ₹{match['price_lakh']}L")
        print(f"🤖 Generated: {result['generated_response'][:100]}...")