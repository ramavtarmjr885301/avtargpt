# # # # import streamlit as st
# # # # import tensorflow as tf
# # # # import pickle
# # # # import numpy as np
# # # # from tensorflow.keras.preprocessing.sequence import pad_sequences
# # # # from tensorflow.keras.layers import Layer, Embedding, Dense, LayerNormalization

# # # # # ===== SAME CLASSES =====
# # # # class MultiHeadAttention(Layer):
# # # #     def __init__(self, embed_dim, num_heads, **kwargs):
# # # #         super().__init__(**kwargs)
# # # #         self.embed_dim = embed_dim
# # # #         self.num_heads = num_heads
# # # #         self.projection_dim = embed_dim // num_heads

# # # #         self.q = Dense(embed_dim)
# # # #         self.k = Dense(embed_dim)
# # # #         self.v = Dense(embed_dim)
# # # #         self.combine = Dense(embed_dim)

# # # #     def split_heads(self, x, batch):
# # # #         x = tf.reshape(x, (batch, -1, self.num_heads, self.projection_dim))
# # # #         return tf.transpose(x, perm=[0,2,1,3])

# # # #     def call(self, inputs):
# # # #         q, k, v = inputs
# # # #         batch = tf.shape(q)[0]

# # # #         q = self.split_heads(self.q(q), batch)
# # # #         k = self.split_heads(self.k(k), batch)
# # # #         v = self.split_heads(self.v(v), batch)

# # # #         score = tf.matmul(q, k, transpose_b=True)
# # # #         score /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
# # # #         weights = tf.nn.softmax(score)

# # # #         attn = tf.matmul(weights, v)
# # # #         attn = tf.transpose(attn, perm=[0,2,1,3])

# # # #         concat = tf.reshape(attn, (batch, -1, self.embed_dim))
# # # #         return self.combine(concat)

# # # # class TransformerBlock(Layer):
# # # #     def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
# # # #         super().__init__(**kwargs)
# # # #         self.att = MultiHeadAttention(embed_dim, num_heads)
# # # #         self.ffn = tf.keras.Sequential([
# # # #             Dense(ff_dim, activation="relu"),
# # # #             Dense(embed_dim)
# # # #         ])
# # # #         self.ln1 = LayerNormalization()
# # # #         self.ln2 = LayerNormalization()

# # # #     def call(self, x):
# # # #         x = self.ln1(x + self.att([x, x, x]))
# # # #         return self.ln2(x + self.ffn(x))

# # # # class TokenAndPositionEmbedding(Layer):
# # # #     def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
# # # #         super().__init__(**kwargs)
# # # #         self.token = Embedding(vocab_size, embed_dim)
# # # #         self.pos = Embedding(maxlen, embed_dim)

# # # #     def call(self, x):
# # # #         positions = tf.range(0, tf.shape(x)[-1])
# # # #         return self.token(x) + self.pos(positions)

# # # # # ===== LOAD MODEL =====
# # # # model = tf.keras.models.load_model(
# # # #     "model.h5",
# # # #     custom_objects={
# # # #         "MultiHeadAttention": MultiHeadAttention,
# # # #         "TransformerBlock": TransformerBlock,
# # # #         "TokenAndPositionEmbedding": TokenAndPositionEmbedding
# # # #     }
# # # # )

# # # # with open("tokenizer.pkl", "rb") as f:
# # # #     tokenizer = pickle.load(f)

# # # # seq_len = 50

# # # # # ===== GENERATE =====
# # # # def generate_text(seed_text, next_words=20):
# # # #     for _ in range(next_words):
# # # #         token_list = tokenizer.texts_to_sequences([seed_text])[0]
# # # #         token_list = pad_sequences([token_list], maxlen=seq_len, padding='pre')

# # # #         pred = model.predict(token_list, verbose=0)
# # # #         index = np.argmax(pred)

# # # #         for word, i in tokenizer.word_index.items():
# # # #             if i == index:
# # # #                 seed_text += " " + word
# # # #                 break

# # # #     return seed_text

# # # # # ===== UI =====
# # # # st.title("🤖 Transformer Text Generator")

# # # # text = st.text_input("Enter text:", "harry potter")

# # # # if st.button("Generate"):
# # # #     st.write(generate_text(text))





# # # from fastapi import FastAPI, HTTPException
# # # from fastapi.middleware.cors import CORSMiddleware
# # # from pydantic import BaseModel
# # # import tensorflow as tf
# # # import pickle
# # # import numpy as np
# # # from tensorflow.keras.preprocessing.sequence import pad_sequences
# # # from tensorflow.keras.layers import Layer, Embedding, Dense, LayerNormalization
# # # import uvicorn

# # # # ===== SAME CLASSES =====
# # # class MultiHeadAttention(Layer):
# # #     def __init__(self, embed_dim, num_heads, **kwargs):
# # #         super().__init__(**kwargs)
# # #         self.embed_dim = embed_dim
# # #         self.num_heads = num_heads
# # #         self.projection_dim = embed_dim // num_heads

# # #         self.q = Dense(embed_dim)
# # #         self.k = Dense(embed_dim)
# # #         self.v = Dense(embed_dim)
# # #         self.combine = Dense(embed_dim)

# # #     def split_heads(self, x, batch):
# # #         x = tf.reshape(x, (batch, -1, self.num_heads, self.projection_dim))
# # #         return tf.transpose(x, perm=[0,2,1,3])

# # #     def call(self, inputs):
# # #         q, k, v = inputs
# # #         batch = tf.shape(q)[0]

# # #         q = self.split_heads(self.q(q), batch)
# # #         k = self.split_heads(self.k(k), batch)
# # #         v = self.split_heads(self.v(v), batch)

# # #         score = tf.matmul(q, k, transpose_b=True)
# # #         score /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
# # #         weights = tf.nn.softmax(score)

# # #         attn = tf.matmul(weights, v)
# # #         attn = tf.transpose(attn, perm=[0,2,1,3])

# # #         concat = tf.reshape(attn, (batch, -1, self.embed_dim))
# # #         return self.combine(concat)

# # # class TransformerBlock(Layer):
# # #     def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
# # #         super().__init__(**kwargs)
# # #         self.att = MultiHeadAttention(embed_dim, num_heads)
# # #         self.ffn = tf.keras.Sequential([
# # #             Dense(ff_dim, activation="relu"),
# # #             Dense(embed_dim)
# # #         ])
# # #         self.ln1 = LayerNormalization()
# # #         self.ln2 = LayerNormalization()

# # #     def call(self, x):
# # #         x = self.ln1(x + self.att([x, x, x]))
# # #         return self.ln2(x + self.ffn(x))

# # # class TokenAndPositionEmbedding(Layer):
# # #     def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
# # #         super().__init__(**kwargs)
# # #         self.token = Embedding(vocab_size, embed_dim)
# # #         self.pos = Embedding(maxlen, embed_dim)

# # #     def call(self, x):
# # #         positions = tf.range(0, tf.shape(x)[-1])
# # #         return self.token(x) + self.pos(positions)

# # # # ===== LOAD MODEL =====
# # # model = tf.keras.models.load_model(
# # #     "model.h5",
# # #     custom_objects={
# # #         "MultiHeadAttention": MultiHeadAttention,
# # #         "TransformerBlock": TransformerBlock,
# # #         "TokenAndPositionEmbedding": TokenAndPositionEmbedding
# # #     }
# # # )

# # # with open("tokenizer.pkl", "rb") as f:
# # #     tokenizer = pickle.load(f)

# # # seq_len = 50

# # # # ===== FASTAPI APP =====
# # # app = FastAPI(title="Text Generation API")

# # # # Enable CORS for React
# # # app.add_middleware(
# # #     CORSMiddleware,
# # #     allow_origins=["http://localhost:3000"],  # React default port
# # #     allow_credentials=True,
# # #     allow_methods=["*"],
# # #     allow_headers=["*"],
# # # )

# # # class GenerateRequest(BaseModel):
# # #     text: str
# # #     next_words: int = 20

# # # class GenerateResponse(BaseModel):
# # #     generated_text: str
# # #     original_text: str

# # # # ===== GENERATE =====
# # # def generate_text(seed_text, next_words=20):
# # #     for _ in range(next_words):
# # #         token_list = tokenizer.texts_to_sequences([seed_text])[0]
# # #         token_list = pad_sequences([token_list], maxlen=seq_len, padding='pre')

# # #         pred = model.predict(token_list, verbose=0)
# # #         index = np.argmax(pred)

# # #         for word, i in tokenizer.word_index.items():
# # #             if i == index:
# # #                 seed_text += " " + word
# # #                 break

# # #     return seed_text

# # # @app.get("/")
# # # async def root():
# # #     return {"message": "Text Generation API is running"}

# # # @app.post("/generate", response_model=GenerateResponse)
# # # async def generate(request: GenerateRequest):
# # #     try:
# # #         generated = generate_text(request.text, request.next_words)
# # #         return GenerateResponse(
# # #             generated_text=generated,
# # #             original_text=request.text
# # #         )
# # #     except Exception as e:
# # #         raise HTTPException(status_code=500, detail=str(e))

# # # if __name__ == "__main__":
# # #     uvicorn.run(app, host="0.0.0.0", port=8000)





# # from fastapi import FastAPI, HTTPException
# # from fastapi.middleware.cors import CORSMiddleware
# # from pydantic import BaseModel
# # import tensorflow as tf
# # import pickle
# # import numpy as np
# # from tensorflow.keras.preprocessing.sequence import pad_sequences
# # from tensorflow.keras.layers import Layer, Embedding, Dense, LayerNormalization
# # import uvicorn
# # import os

# # # ===== SAME CLASSES =====
# # class MultiHeadAttention(Layer):
# #     def __init__(self, embed_dim, num_heads, **kwargs):
# #         super().__init__(**kwargs)
# #         self.embed_dim = embed_dim
# #         self.num_heads = num_heads
# #         self.projection_dim = embed_dim // num_heads

# #         self.q = Dense(embed_dim)
# #         self.k = Dense(embed_dim)
# #         self.v = Dense(embed_dim)
# #         self.combine = Dense(embed_dim)

# #     def split_heads(self, x, batch):
# #         x = tf.reshape(x, (batch, -1, self.num_heads, self.projection_dim))
# #         return tf.transpose(x, perm=[0,2,1,3])

# #     def call(self, inputs):
# #         q, k, v = inputs
# #         batch = tf.shape(q)[0]

# #         q = self.split_heads(self.q(q), batch)
# #         k = self.split_heads(self.k(k), batch)
# #         v = self.split_heads(self.v(v), batch)

# #         score = tf.matmul(q, k, transpose_b=True)
# #         score /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
# #         weights = tf.nn.softmax(score)

# #         attn = tf.matmul(weights, v)
# #         attn = tf.transpose(attn, perm=[0,2,1,3])

# #         concat = tf.reshape(attn, (batch, -1, self.embed_dim))
# #         return self.combine(concat)

# # class TransformerBlock(Layer):
# #     def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
# #         super().__init__(**kwargs)
# #         self.att = MultiHeadAttention(embed_dim, num_heads)
# #         self.ffn = tf.keras.Sequential([
# #             Dense(ff_dim, activation="relu"),
# #             Dense(embed_dim)
# #         ])
# #         self.ln1 = LayerNormalization()
# #         self.ln2 = LayerNormalization()

# #     def call(self, x):
# #         x = self.ln1(x + self.att([x, x, x]))
# #         return self.ln2(x + self.ffn(x))

# # class TokenAndPositionEmbedding(Layer):
# #     def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
# #         super().__init__(**kwargs)
# #         self.token = Embedding(vocab_size, embed_dim)
# #         self.pos = Embedding(maxlen, embed_dim)

# #     def call(self, x):
# #         positions = tf.range(0, tf.shape(x)[-1])
# #         return self.token(x) + self.pos(positions)

# # # ===== LOAD MODEL =====
# # print("Loading model...")
# # try:
# #     model = tf.keras.models.load_model(
# #         "model.h5",
# #         custom_objects={
# #             "MultiHeadAttention": MultiHeadAttention,
# #             "TransformerBlock": TransformerBlock,
# #             "TokenAndPositionEmbedding": TokenAndPositionEmbedding
# #         }
# #     )
# #     print("Model loaded successfully!")
# # except Exception as e:
# #     print(f"Error loading model: {e}")
# #     model = None

# # print("Loading tokenizer...")
# # try:
# #     with open("tokenizer.pkl", "rb") as f:
# #         tokenizer = pickle.load(f)
# #     print("Tokenizer loaded successfully!")
# # except Exception as e:
# #     print(f"Error loading tokenizer: {e}")
# #     tokenizer = None

# # seq_len = 50

# # # ===== FASTAPI APP =====
# # app = FastAPI(title="Text Generation API")

# # # Enable CORS for React
# # app.add_middleware(
# #     CORSMiddleware,
# #     allow_origins=[
# #         "http://localhost:3000",  # React default
# #         "http://localhost:3001",  # Alternative React port
# #         "http://127.0.0.1:3000",
# #         "http://127.0.0.1:3001",
# #     ],
# #     allow_credentials=True,
# #     allow_methods=["*"],
# #     allow_headers=["*"],
# # )

# # class GenerateRequest(BaseModel):
# #     text: str
# #     next_words: int = 20

# # class ChatRequest(BaseModel):
# #     message: str
# #     max_tokens: int = 50

# # class GenerateResponse(BaseModel):
# #     generated_text: str
# #     original_text: str

# # class ChatResponse(BaseModel):
# #     response: str
# #     success: bool

# # # ===== GENERATE FUNCTIONS =====
# # def generate_text(seed_text, next_words=20):
# #     if model is None or tokenizer is None:
# #         return "Model or tokenizer not loaded properly"
    
# #     try:
# #         for _ in range(next_words):
# #             token_list = tokenizer.texts_to_sequences([seed_text])[0]
# #             token_list = pad_sequences([token_list], maxlen=seq_len, padding='pre')

# #             pred = model.predict(token_list, verbose=0)
# #             index = np.argmax(pred)

# #             for word, i in tokenizer.word_index.items():
# #                 if i == index:
# #                     seed_text += " " + word
# #                     break

# #         return seed_text
# #     except Exception as e:
# #         return f"Error generating text: {str(e)}"

# # # ===== API ENDPOINTS =====
# # @app.get("/")
# # async def root():
# #     return {
# #         "message": "Text Generation API is running",
# #         "status": "active",
# #         "model_loaded": model is not None,
# #         "tokenizer_loaded": tokenizer is not None
# #     }

# # @app.get("/health")
# # async def health_check():
# #     return {
# #         "status": "healthy",
# #         "model_loaded": model is not None,
# #         "tokenizer_loaded": tokenizer is not None
# #     }

# # @app.get("/dataset-info")
# # async def dataset_info():
# #     return {
# #         "name": "Text Generation Model",
# #         "type": "Transformer-based",
# #         "max_sequence_length": seq_len,
# #         "vocabulary_size": len(tokenizer.word_index) if tokenizer else 0,
# #         "model_loaded": model is not None
# #     }

# # @app.post("/generate", response_model=GenerateResponse)
# # async def generate(request: GenerateRequest):
# #     if model is None or tokenizer is None:
# #         raise HTTPException(status_code=503, detail="Model or tokenizer not loaded")
    
# #     try:
# #         generated = generate_text(request.text, request.next_words)
# #         return GenerateResponse(
# #             generated_text=generated,
# #             original_text=request.text
# #         )
# #     except Exception as e:
# #         raise HTTPException(status_code=500, detail=str(e))

# # @app.post("/chat", response_model=ChatResponse)
# # async def chat(request: ChatRequest):
# #     if model is None or tokenizer is None:
# #         raise HTTPException(status_code=503, detail="Model or tokenizer not loaded")
    
# #     try:
# #         # Use max_tokens as next_words
# #         generated = generate_text(request.message, request.max_tokens)
# #         return ChatResponse(
# #             response=generated,
# #             success=True
# #         )
# #     except Exception as e:
# #         return ChatResponse(
# #             response=f"Error: {str(e)}",
# #             success=False
# #         )

# # @app.post("/generate-text")
# # async def generate_text_endpoint(request: GenerateRequest):
# #     if model is None or tokenizer is None:
# #         raise HTTPException(status_code=503, detail="Model or tokenizer not loaded")
    
# #     try:
# #         generated = generate_text(request.text, request.next_words)
# #         return {
# #             "generated_text": generated,
# #             "original_text": request.text,
# #             "success": True
# #         }
# #     except Exception as e:
# #         return {
# #             "generated_text": "",
# #             "original_text": request.text,
# #             "success": False,
# #             "error": str(e)
# #         }

# # if __name__ == "__main__":
# #     # Check if model files exist
# #     if not os.path.exists("model.h5"):
# #         print("WARNING: model.h5 not found in current directory!")
# #     if not os.path.exists("tokenizer.pkl"):
# #         print("WARNING: tokenizer.pkl not found in current directory!")
    
# #     uvicorn.run(
# #         app,
# #         host="0.0.0.0",
# #         port=8000,
# #         log_level="info"
# #     )






# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from typing import List, Optional, Dict, Any
# import pandas as pd
# import numpy as np
# import pickle
# import os
# import json
# from datetime import datetime
# import re

# # ===== DATA LOADING =====
# def load_property_data():
#     """Load property data from CSV or create sample data"""
#     # Try to load from CSV if exists
#     csv_path = "properties.csv"
#     if os.path.exists(csv_path):
#         df = pd.read_csv(csv_path)
#         return df.to_dict('records')
    
#     # Sample data if no CSV exists
#     sample_properties = [
#         {
#             "id": 1,
#             "title": "3BHK Apartment in Sector 150",
#             "city": "Noida",
#             "locality": "Sector 150",
#             "bhk": 3,
#             "price_lakh": 55,
#             "area_sqft": 1350,
#             "builder": "ATS Group",
#             "possession_status": "Ready to Move",
#             "amenities": ["Swimming Pool", "Gym", "Club House"],
#             "description": "Spacious 3BHK apartment with modern amenities in Sector 150, Noida.",
#             "reasons": ["Great location", "Excellent builder", "Ready to move"]
#         },
#         {
#             "id": 2,
#             "title": "4BHK Villa in Sector 79",
#             "city": "Gurugram",
#             "locality": "Sector 79",
#             "bhk": 4,
#             "price_lakh": 95,
#             "area_sqft": 2500,
#             "builder": "DLF",
#             "possession_status": "Under Construction",
#             "amenities": ["Private Garden", "Swimming Pool", "Security"],
#             "description": "Luxury villa with garden and premium amenities in Gurugram.",
#             "reasons": ["Premium location", "Trusted builder", "Luxury living"]
#         },
#         {
#             "id": 3,
#             "title": "2BHK Flat in Sector 16",
#             "city": "Greater Noida",
#             "locality": "Sector 16",
#             "bhk": 2,
#             "price_lakh": 32,
#             "area_sqft": 950,
#             "builder": "Jaypee Infratech",
#             "possession_status": "Ready to Move",
#             "amenities": ["Park", "Community Hall"],
#             "description": "Affordable 2BHK in Greater Noida with good connectivity.",
#             "reasons": ["Affordable", "Ready to move", "Good connectivity"]
#         },
#         {
#             "id": 4,
#             "title": "3BHK Apartment in Sector 137",
#             "city": "Noida",
#             "locality": "Sector 137",
#             "bhk": 3,
#             "price_lakh": 68,
#             "area_sqft": 1500,
#             "builder": "Godrej Properties",
#             "possession_status": "Ready to Move",
#             "amenities": ["Swimming Pool", "Gym", "Tennis Court"],
#             "description": "Premium 3BHK with world-class amenities in Noida.",
#             "reasons": ["Premium amenities", "Great connectivity", "Ready to move"]
#         },
#         {
#             "id": 5,
#             "title": "2BHK in Sector 62",
#             "city": "Gurugram",
#             "locality": "Sector 62",
#             "bhk": 2,
#             "price_lakh": 45,
#             "area_sqft": 1100,
#             "builder": "Brigade Group",
#             "possession_status": "Under Construction",
#             "amenities": ["Gym", "Club House", "Security"],
#             "description": "2BHK apartment with excellent connectivity in Gurugram.",
#             "reasons": ["Good location", "Affordable", "Trusted builder"]
#         },
#         {
#             "id": 6,
#             "title": "3BHK in Sector Omicron",
#             "city": "Greater Noida West",
#             "locality": "Sector Omicron",
#             "bhk": 3,
#             "price_lakh": 48,
#             "area_sqft": 1400,
#             "builder": "Supertech",
#             "possession_status": "Ready to Move",
#             "amenities": ["Swimming Pool", "Club House"],
#             "description": "Value for money 3BHK in Greater Noida West.",
#             "reasons": ["Good value", "Ready to move", "Growing area"]
#         },
#         {
#             "id": 7,
#             "title": "4BHK Apartment in Golf Course Road",
#             "city": "Gurugram",
#             "locality": "Golf Course Road",
#             "bhk": 4,
#             "price_lakh": 120,
#             "area_sqft": 2800,
#             "builder": "Tata Housing",
#             "possession_status": "Ready to Move",
#             "amenities": ["Golf Course View", "Swimming Pool", "Gym"],
#             "description": "Premium 4BHK with stunning golf course views.",
#             "reasons": ["Premium view", "Luxury living", "Trusted builder"]
#         },
#         {
#             "id": 8,
#             "title": "1BHK in Sector 71",
#             "city": "Noida",
#             "locality": "Sector 71",
#             "bhk": 1,
#             "price_lakh": 22,
#             "area_sqft": 650,
#             "builder": "3C Company",
#             "possession_status": "Ready to Move",
#             "amenities": ["Security", "Park"],
#             "description": "Affordable 1BHK perfect for singles and small families.",
#             "reasons": ["Very affordable", "Good location", "Ready to move"]
#         }
#     ]
    
#     # Save sample data to CSV for future use
#     df = pd.DataFrame(sample_properties)
#     df.to_csv("properties.csv", index=False)
#     return sample_properties

# # Load properties
# properties = load_property_data()

# # ===== KNOWLEDGE BASE FOR BETTER RESPONSES =====
# CITY_KNOWLEDGE = {
#     "Noida": {
#         "keywords": ["IT hub", "corporate", "high-rise", "sectors", "expressway", "metro"],
#         "avg_price": 65,
#         "description": "Noida offers premium properties with excellent connectivity and modern infrastructure."
#     },
#     "Greater Noida": {
#         "keywords": ["expansive", "affordable", "green", "university", "future growth", "sports city"],
#         "avg_price": 45,
#         "description": "Greater Noida provides affordable properties with great potential for future growth."
#     },
#     "Greater Noida West": {
#         "keywords": ["emerging", "affordable", "growing infrastructure", "connectivity"],
#         "avg_price": 40,
#         "description": "Greater Noida West is an emerging real estate destination with affordable options."
#     },
#     "Gurugram": {
#         "keywords": ["corporate", "luxury", "golf course", "cyber hub", "millennials", "high-rise"],
#         "avg_price": 85,
#         "description": "Gurugram is the corporate hub with luxury properties and world-class amenities."
#     }
# }

# # ===== QUERY UNDERSTANDING =====
# def extract_query_intent(query):
#     """Extract intent, city, budget, BHK from user query"""
#     query = query.lower()
    
#     # City detection
#     cities = ["noida", "greater noida", "gurugram", "greater noida west"]
#     city = None
#     for c in cities:
#         if c in query:
#             city = c.title()
#             break
    
#     # BHK detection
#     bhk_match = re.search(r'(\d+)\s*bhk', query)
#     bhk = int(bhk_match.group(1)) if bhk_match else None
    
#     # Budget detection
#     budget_match = re.search(r'(\d+)\s*(lakh|crore)', query)
#     budget = None
#     if budget_match:
#         budget = int(budget_match.group(1))
#         if "crore" in budget_match.group(2):
#             budget *= 100  # Convert crore to lakhs
    
#     # Max price from query like "under 60 lakh"
#     max_price_match = re.search(r'under\s*(\d+)\s*lakh', query)
#     max_price = int(max_price_match.group(1)) if max_price_match else None
    
#     # Family size mentions
#     family_size = None
#     if "family" in query:
#         family_match = re.search(r'(\d+)\s*member', query)
#         if family_match:
#             family_size = int(family_match.group(1))
#             if family_size <= 3:
#                 bhk = bhk or 2
#             elif family_size <= 5:
#                 bhk = bhk or 3
#             else:
#                 bhk = bhk or 4
    
#     return {
#         "city": city,
#         "bhk": bhk,
#         "budget": budget,
#         "max_price": max_price,
#         "family_size": family_size,
#         "raw": query
#     }

# def search_properties(intent):
#     """Search properties based on intent"""
#     results = []
    
#     for prop in properties:
#         score = 0
#         matches = []
        
#         # City match
#         if intent["city"] and prop["city"] == intent["city"]:
#             score += 3
#             matches.append(f"{intent['city']} match")
        
#         # BHK match
#         if intent["bhk"] and prop["bhk"] == intent["bhk"]:
#             score += 2
#             matches.append(f"{intent['bhk']}BHK match")
#         elif intent["bhk"] and prop["bhk"] >= intent["bhk"]:
#             score += 1
        
#         # Budget match
#         if intent["max_price"] and prop["price_lakh"] <= intent["max_price"]:
#             score += 2
#             matches.append(f"Within ₹{intent['max_price']}L budget")
#         elif intent["budget"] and prop["price_lakh"] <= intent["budget"]:
#             score += 2
#             matches.append(f"Within ₹{intent['budget']}L budget")
#         elif intent["budget"]:
#             # Try to find properties within 20% of budget
#             if prop["price_lakh"] <= intent["budget"] * 1.2:
#                 score += 1
        
#         # Family size logic
#         if intent["family_size"]:
#             if intent["family_size"] <= 3 and prop["bhk"] >= 2:
#                 score += 1
#             elif intent["family_size"] > 3 and prop["bhk"] >= 3:
#                 score += 1
        
#         # Keyword matching in description
#         keywords = ["affordable", "premium", "ready", "prime", "luxury", "value"]
#         desc_words = prop["description"].lower().split()
#         for kw in keywords:
#             if kw in desc_words:
#                 score += 0.5
        
#         if score > 0:
#             prop_copy = prop.copy()
#             prop_copy["reasons"] = matches[:3]
#             prop_copy["score"] = score
#             results.append(prop_copy)
    
#     # Sort by score descending
#     results.sort(key=lambda x: x["score"], reverse=True)
#     return results[:5]  # Return top 5

# def get_dataset_info():
#     """Get dataset statistics"""
#     df = pd.DataFrame(properties)
#     city_counts = df['city'].value_counts().to_dict()
    
#     return {
#         "total_properties": len(properties),
#         "properties_by_city": city_counts,
#         "cities": list(city_counts.keys()),
#         "avg_price_by_city": df.groupby('city')['price_lakh'].mean().round(2).to_dict(),
#         "bhk_distribution": df['bhk'].value_counts().to_dict(),
#         "last_updated": datetime.now().isoformat()
#     }

# def generate_response(query, recommendations):
#     """Generate a natural language response"""
#     intent = extract_query_intent(query)
    
#     if not recommendations:
#         return "I couldn't find properties matching your criteria. Could you try different filters like city, budget, or BHK requirement?"
    
#     city_info = CITY_KNOWLEDGE.get(intent["city"], {})
#     city_desc = city_info.get("description", f"Properties in {intent['city']}" if intent["city"] else "properties")
    
#     total_price = sum(r["price_lakh"] for r in recommendations)
#     avg_price = total_price / len(recommendations) if recommendations else 0
    
#     response_parts = [
#         f"🏙️ Here are {len(recommendations)} great options in {intent['city'] or 'your preferred locations'}:\n"
#     ]
    
#     if intent["budget"] or intent["max_price"]:
#         budget_val = intent["max_price"] or intent["budget"]
#         response_parts.append(f"💫 Properties within ₹{budget_val}L budget:")
    
#     for rec in recommendations[:3]:
#         response_parts.append(
#             f"• ⭐ {rec['title']} — ₹{rec['price_lakh']}L, {rec['area_sqft']} sqft\n"
#             f"  {', '.join(rec.get('reasons', ['Great option'])[:2])}"
#         )
    
#     if len(recommendations) > 3:
#         response_parts.append(f"\nPlus {len(recommendations) - 3} more options available!")
    
#     response_parts.append(f"\n💡 {city_desc}")
#     response_parts.append("\nWould you like more details about any of these properties?")
    
#     return "\n".join(response_parts)

# # ===== FASTAPI APP =====
# app = FastAPI(title="PropertyWala AI", description="Real Estate Property Chat API")

# # Enable CORS
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[
#         "http://localhost:3000",
#         "http://localhost:3001",
#         "http://127.0.0.1:3000",
#         "http://127.0.0.1:3001",
#         "http://localhost:5173",  # Vite default
#     ],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # ===== PYDANTIC MODELS =====
# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatRequest(BaseModel):
#     messages: List[ChatMessage]

# class PropertyRecommendation(BaseModel):
#     id: int
#     title: str
#     city: str
#     locality: str
#     bhk: int
#     price_lakh: float
#     area_sqft: int
#     builder: str
#     possession_status: str
#     amenities: List[str]
#     description: str
#     reasons: Optional[List[str]] = []

# class ChatResponse(BaseModel):
#     reply: str
#     recommendations: Optional[List[PropertyRecommendation]] = []

# class DatasetInfoResponse(BaseModel):
#     total_properties: int
#     properties_by_city: Dict[str, int]
#     cities: List[str]
#     avg_price_by_city: Dict[str, float]
#     bhk_distribution: Dict[int, int]
#     last_updated: str

# # ===== API ENDPOINTS =====
# @app.get("/")
# async def root():
#     return {
#         "message": "PropertyWala AI API",
#         "status": "running",
#         "endpoints": ["/chat", "/dataset-info", "/properties/{id}", "/properties/{id}/related"]
#     }

# @app.get("/dataset-info", response_model=DatasetInfoResponse)
# async def dataset_info():
#     return get_dataset_info()

# @app.post("/chat", response_model=ChatResponse)
# async def chat(request: ChatRequest):
#     """Main chat endpoint"""
#     # Get the last user message
#     user_messages = [msg for msg in request.messages if msg.role == "user"]
#     if not user_messages:
#         raise HTTPException(status_code=400, detail="No user message found")
    
#     last_message = user_messages[-1].content
    
#     # Extract intent and search
#     intent = extract_query_intent(last_message)
#     matches = search_properties(intent)
    
#     # Generate response
#     reply = generate_response(last_message, matches)
    
#     # Format recommendations for response
#     recommendations = []
#     for match in matches[:5]:
#         rec = PropertyRecommendation(
#             id=match["id"],
#             title=match["title"],
#             city=match["city"],
#             locality=match["locality"],
#             bhk=match["bhk"],
#             price_lakh=match["price_lakh"],
#             area_sqft=match["area_sqft"],
#             builder=match["builder"],
#             possession_status=match["possession_status"],
#             amenities=match.get("amenities", []),
#             description=match["description"],
#             reasons=match.get("reasons", [])
#         )
#         recommendations.append(rec)
    
#     return ChatResponse(
#         reply=reply,
#         recommendations=recommendations if recommendations else None
#     )

# @app.get("/properties/{property_id}")
# async def get_property(property_id: int):
#     """Get a specific property by ID"""
#     for prop in properties:
#         if prop["id"] == property_id:
#             return prop
#     raise HTTPException(status_code=404, detail="Property not found")

# @app.get("/properties/{property_id}/related")
# async def get_related_properties(property_id: int):
#     """Get related properties"""
#     # Find the property
#     target_prop = None
#     for prop in properties:
#         if prop["id"] == property_id:
#             target_prop = prop
#             break
    
#     if not target_prop:
#         raise HTTPException(status_code=404, detail="Property not found")
    
#     # Find related properties (same city, similar BHK, similar price range)
#     related = []
#     for prop in properties:
#         if prop["id"] == property_id:
#             continue
        
#         score = 0
#         if prop["city"] == target_prop["city"]:
#             score += 2
#         if prop["bhk"] == target_prop["bhk"]:
#             score += 2
#         if abs(prop["price_lakh"] - target_prop["price_lakh"]) <= 20:
#             score += 1
        
#         if score >= 2:
#             related.append(prop)
    
#     # Sort by score and limit
#     related.sort(key=lambda x: (
#         x["city"] == target_prop["city"],
#         x["bhk"] == target_prop["bhk"],
#         -abs(x["price_lakh"] - target_prop["price_lakh"])
#     ), reverse=True)
    
#     return {"related": related[:4]}

# # ===== DATA INITIALIZATION =====
# @app.on_event("startup")
# async def startup_event():
#     """Initialize data on startup"""
#     global properties
#     print(f"✅ Loaded {len(properties)} properties")
#     print(f"📊 Cities: {list(pd.DataFrame(properties)['city'].unique())}")

# if __name__ == "__main__":
#     import uvicorn
    
#     # Create sample CSV if it doesn't exist
#     if not os.path.exists("properties.csv"):
#         df = pd.DataFrame(properties)
#         df.to_csv("properties.csv", index=False)
#         print("✅ Created sample properties.csv")
    
#     print("🏠 PropertyWala AI Backend Starting...")
#     print(f"📊 {len(properties)} properties loaded")
#     print("🚀 Server running at http://localhost:8000")
#     print("📝 API Documentation at http://localhost:8000/docs")
    
#     uvicorn.run(
#         app,
#         host="0.0.0.0",
#         port=8000,
#         log_level="info"
#     )







from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import pickle
import os
import json
from datetime import datetime
import re
from inference import get_recommender, PropertyRecommender

# ===== DATA LOADING =====
def load_property_data():
    """Load property data from JSON file"""
    json_path = "listing.json"
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data
    
    # Fallback to CSV if JSON doesn't exist
    csv_path = "properties.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        return df.to_dict('records')
    
    return []

# Load properties
properties = load_property_data()
print(f"✅ Loaded {len(properties)} properties")

# Initialize recommender
try:
    recommender = get_recommender()
    print("✅ Loaded Transformer model")
except Exception as e:
    print(f"⚠️ Model not loaded: {e}")
    recommender = None

# ===== KNOWLEDGE BASE =====
CITY_KNOWLEDGE = {
    "Noida": {
        "keywords": ["IT hub", "corporate", "high-rise", "sectors", "expressway", "metro"],
        "avg_price": 65,
        "description": "Noida offers premium properties with excellent connectivity and modern infrastructure."
    },
    "Greater Noida": {
        "keywords": ["expansive", "affordable", "green", "university", "future growth", "sports city"],
        "avg_price": 45,
        "description": "Greater Noida provides affordable properties with great potential for future growth."
    },
    "Greater Noida West": {
        "keywords": ["emerging", "affordable", "growing infrastructure", "connectivity"],
        "avg_price": 40,
        "description": "Greater Noida West is an emerging real estate destination with affordable options."
    },
    "Gurugram": {
        "keywords": ["corporate", "luxury", "golf course", "cyber hub", "millennials", "high-rise"],
        "avg_price": 85,
        "description": "Gurugram is the corporate hub with luxury properties and world-class amenities."
    }
}

# ===== QUERY UNDERSTANDING =====
def extract_query_intent(query):
    """Extract intent from user query"""
    query = query.lower()
    
    # City detection
    cities = ["noida", "greater noida", "gurugram", "greater noida west"]
    city = None
    for c in cities:
        if c in query:
            city = c.title()
            break
    
    # BHK detection
    bhk_match = re.search(r'(\d+)\s*bhk', query)
    bhk = int(bhk_match.group(1)) if bhk_match else None
    
    # Budget detection
    budget_match = re.search(r'(\d+)\s*(lakh|crore)', query)
    budget = None
    if budget_match:
        budget = int(budget_match.group(1))
        if "crore" in budget_match.group(2):
            budget *= 100
    
    # Max price
    max_price_match = re.search(r'under\s*(\d+)\s*lakh', query)
    max_price = int(max_price_match.group(1)) if max_price_match else None
    
    return {
        "city": city,
        "bhk": bhk,
        "budget": budget,
        "max_price": max_price,
        "raw": query
    }

def search_properties(intent):
    """Search properties with AI-enhanced scoring"""
    results = []
    
    for prop in properties:
        score = 0
        matches = []
        
        # City match
        if intent["city"] and prop.get("city") == intent["city"]:
            score += 3
            matches.append(f"{intent['city']} match")
        
        # BHK match
        if intent["bhk"]:
            if prop.get("bhk") == intent["bhk"]:
                score += 2
                matches.append(f"{intent['bhk']}BHK match")
            elif prop.get("bhk", 0) >= intent["bhk"]:
                score += 1
        
        # Budget match
        if intent["max_price"] and prop.get("price_lakh", 0) <= intent["max_price"]:
            score += 2
            matches.append(f"Within ₹{intent['max_price']}L budget")
        elif intent["budget"] and prop.get("price_lakh", 0) <= intent["budget"]:
            score += 2
            matches.append(f"Within ₹{intent['budget']}L budget")
        
        if score > 0:
            prop_copy = prop.copy()
            prop_copy["reasons"] = matches[:3]
            prop_copy["score"] = score
            results.append(prop_copy)
    
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:5]

def generate_response(query, recommendations):
    """Generate natural language response"""
    intent = extract_query_intent(query)
    
    if not recommendations:
        return "I couldn't find properties matching your criteria. Could you try different filters like city, budget, or BHK requirement?"
    
    city_info = CITY_KNOWLEDGE.get(intent.get("city", ""), {})
    city_desc = city_info.get("description", "properties")
    
    response_parts = [
        f"🏙️ Here are {len(recommendations)} great options in {intent.get('city', 'your preferred locations')}:\n"
    ]
    
    if intent.get("max_price"):
        response_parts.append(f"💫 Properties within ₹{intent['max_price']}L budget:")
    
    for rec in recommendations[:3]:
        response_parts.append(
            f"• ⭐ {rec['title']} — ₹{rec['price_lakh']}L, {rec['area_sqft']} sqft\n"
            f"  {', '.join(rec.get('reasons', ['Great option'])[:2])}"
        )
    
    if len(recommendations) > 3:
        response_parts.append(f"\nPlus {len(recommendations) - 3} more options available!")
    
    response_parts.append(f"\n💡 {city_desc}")
    response_parts.append("\nWould you like more details about any of these properties?")
    
    # Add AI-generated text if available
    if recommender:
        try:
            ai_text = recommender.generate_text(query, 10)
            response_parts.append(f"\n🤖 AI Suggestion: {ai_text[:100]}...")
        except:
            pass
    
    return "\n".join(response_parts)

# ===== FASTAPI APP =====
app = FastAPI(title="PropertyWala AI with Transformer")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== PYDANTIC MODELS =====
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]

class PropertyRecommendation(BaseModel):
    id: int
    title: str
    city: str
    locality: str
    bhk: int
    price_lakh: float
    area_sqft: int
    builder: str
    possession_status: str
    amenities: List[str]
    description: str
    reasons: Optional[List[str]] = []
    score: Optional[float] = None

class ChatResponse(BaseModel):
    reply: str
    recommendations: Optional[List[PropertyRecommendation]] = []

class DatasetInfoResponse(BaseModel):
    total_properties: int
    properties_by_city: Dict[str, int]
    cities: List[str]
    avg_price_by_city: Dict[str, float]
    bhk_distribution: Dict[int, int]
    model_loaded: bool
    last_updated: str

# ===== API ENDPOINTS =====
@app.get("/")
async def root():
    return {
        "message": "PropertyWala AI with Transformer Model",
        "status": "running",
        "model_loaded": recommender is not None and recommender.model is not None
    }

@app.get("/dataset-info", response_model=DatasetInfoResponse)
async def dataset_info():
    df = pd.DataFrame(properties)
    return {
        "total_properties": len(properties),
        "properties_by_city": df['city'].value_counts().to_dict(),
        "cities": list(df['city'].unique()),
        "avg_price_by_city": df.groupby('city')['price_lakh'].mean().round(2).to_dict(),
        "bhk_distribution": df['bhk'].value_counts().to_dict(),
        "model_loaded": recommender is not None and recommender.model is not None,
        "last_updated": datetime.now().isoformat()
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint with Transformer AI"""
    user_messages = [msg for msg in request.messages if msg.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")
    
    last_message = user_messages[-1].content
    
    # Use recommender if available
    if recommender and recommender.model:
        try:
            # Get AI-enhanced recommendations
            result = recommender.get_recommendations(last_message)
            
            if result['matches']:
                # Format response
                intent = result['intent']
                reply = f"🏠 Found {len(result['matches'])} matching properties!\n\n"
                
                for match in result['matches'][:3]:
                    reply += f"• {match['title']} - ₹{match['price_lakh']}L, {match['area_sqft']} sqft\n"
                    if match.get('reasons'):
                        reply += f"  {', '.join(match['reasons'][:2])}\n"
                
                reply += f"\n🤖 {result['generated_response'][:150]}..."
                
                # Format recommendations
                recommendations = []
                for match in result['matches'][:5]:
                    rec = PropertyRecommendation(
                        id=match["id"],
                        title=match["title"],
                        city=match["city"],
                        locality=match["locality"],
                        bhk=match["bhk"],
                        price_lakh=match["price_lakh"],
                        area_sqft=match["area_sqft"],
                        builder=match["builder"],
                        possession_status=match["possession_status"],
                        amenities=match.get("amenities", []),
                        description=match["description"],
                        reasons=match.get("reasons", []),
                        score=match.get("score", 0)
                    )
                    recommendations.append(rec)
                
                return ChatResponse(
                    reply=reply,
                    recommendations=recommendations
                )
        except Exception as e:
            print(f"⚠️ Error using AI model: {e}")
            # Fallback to rule-based
    
    # Fallback: Use rule-based search
    intent = extract_query_intent(last_message)
    matches = search_properties(intent)
    reply = generate_response(last_message, matches)
    
    recommendations = []
    for match in matches[:5]:
        rec = PropertyRecommendation(
            id=match["id"],
            title=match["title"],
            city=match["city"],
            locality=match["locality"],
            bhk=match["bhk"],
            price_lakh=match["price_lakh"],
            area_sqft=match["area_sqft"],
            builder=match["builder"],
            possession_status=match["possession_status"],
            amenities=match.get("amenities", []),
            description=match["description"],
            reasons=match.get("reasons", [])
        )
        recommendations.append(rec)
    
    return ChatResponse(
        reply=reply,
        recommendations=recommendations if recommendations else None
    )

@app.get("/properties/{property_id}")
async def get_property(property_id: int):
    """Get a specific property by ID"""
    for prop in properties:
        if prop["id"] == property_id:
            return prop
    raise HTTPException(status_code=404, detail="Property not found")

@app.get("/properties/{property_id}/related")
async def get_related_properties(property_id: int):
    """Get related properties"""
    target_prop = None
    for prop in properties:
        if prop["id"] == property_id:
            target_prop = prop
            break
    
    if not target_prop:
        raise HTTPException(status_code=404, detail="Property not found")
    
    related = []
    for prop in properties:
        if prop["id"] == property_id:
            continue
        
        score = 0
        if prop["city"] == target_prop["city"]:
            score += 2
        if prop["bhk"] == target_prop["bhk"]:
            score += 2
        if abs(prop["price_lakh"] - target_prop["price_lakh"]) <= 20:
            score += 1
        
        if score >= 2:
            related.append(prop)
    
    related.sort(key=lambda x: (
        x["city"] == target_prop["city"],
        x["bhk"] == target_prop["bhk"],
        -abs(x["price_lakh"] - target_prop["price_lakh"])
    ), reverse=True)
    
    return {"related": related[:4]}

# ===== STARTUP =====
if __name__ == "__main__":
    import uvicorn
    
    print("🏠 PropertyWala AI with Transformer Backend")
    print(f"📊 {len(properties)} properties loaded")
    print(f"🤖 Model loaded: {recommender is not None and recommender.model is not None}")
    print("🚀 Server running at http://localhost:8000")
    print("📝 API Documentation at http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
    #hhh
    #gh7n
    #kjyfdfgyuhiiuuyttdfy