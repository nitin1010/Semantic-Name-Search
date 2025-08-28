#!/usr/bin/env python3

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pathlib import Path
from typing import List, Tuple


class VectorNameMatcher:

    def __init__(self):
        self.model_name = "all-MiniLM-L6-v2"
        self.index_dir = Path(".index")
        self.index_file = self.index_dir / "faiss_index.bin"
        self.names_file = self.index_dir / "names.pkl"

        self.names = [
            "Geetha", "Gita", "Gitu", "Geeta", "Githa", "Githu",
            "Reeta", "Rita", "Reetha", "Meeta", "Mita",
            "Pooja", "Puja", "Poojah", "Pujah", "Puuja",
            "Sunita", "Sunitah", "Suneeta", "Sunitha", "Sunetha",
            "Anita", "Anitha", "Ankita", "Ankitha", "Aniketha",
            "Priya", "Preeya", "Preya", "Priyah", "Preeyah",
            "Shreya", "Shriya", "Shreeya", "Shreyah", "Shriyah",
            "Karthik", "Kartik", "Karthick", "Kartick", "Karthiik",
            "Arjun", "Arjuna", "Arjunh", "Arjoon", "Arjuun",
            "Raj", "Raju", "Raja", "Rajah", "Raaj",
            "Sunil", "Suneel", "Suniil", "Suneal", "Suniel",
            "Vinod", "Vinoth", "Vinodh", "Vinode", "Vinodhe",
            "Vivek", "Vivaek", "Vivaak", "Viveke", "Viveek",
            "Sanjay", "Sanjai", "Sanjhay", "Sanjey", "Sanjaay",
            "Ajay", "Ajai", "Ajaay", "Ajey", "Ajaey",
            "Vivaan", "Vivan", "Vivaann", "Viivaan", "Vivvan",
            "Vihaan", "Vihan", "Vihaann", "Viihaan", "Vihhan",
            "Mohan", "Mohun", "Mohaan", "Mohhan", "Moohaan",
            "Rahul", "Raahul", "Rahool", "Rahuul", "Rahull"
        ]

        self.model = None
        self.index = None

    def _ensure_index_dir(self) -> None:
        self.index_dir.mkdir(exist_ok=True)

    def _load_model(self) -> None:
        if self.model is None:
            print("Loading sentence-transformer model...")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully!")

    def _build_faiss_index(self) -> None:
        print("Building FAISS index...")
        self._load_model()

        embeddings = self.model.encode(self.names, convert_to_tensor=False, show_progress_bar=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self._ensure_index_dir()
        faiss.write_index(self.index, str(self.index_file))

        with open(self.names_file, 'wb') as f:
            pickle.dump(self.names, f)

        print(f"FAISS index built successfully! Indexed {len(self.names)} names.")

    def _load_existing_index(self) -> bool:
        if not (self.index_file.exists() and self.names_file.exists()):
            return False

        try:
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(str(self.index_file))

            with open(self.names_file, 'rb') as f:
                stored_names = pickle.load(f)

            if stored_names != self.names:
                print("Dataset changed, rebuilding index...")
                return False

            print(f"Index loaded! {len(self.names)} names available for search.")
            return True

        except Exception as e:
            print(f"Error loading index: {e}")
            return False

    def initialize(self) -> None:
        self._load_model()

        if not self._load_existing_index():
            self._build_faiss_index()

    def search_similar_names(self, query_name: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.index is None or self.model is None:
            raise RuntimeError("Matcher not initialized. Call initialize() first.")

        query_embedding = self.model.encode([query_name], convert_to_tensor=False)
        query_embedding = np.array(query_embedding, dtype=np.float32)
        faiss.normalize_L2(query_embedding)

        similarities, indices = self.index.search(query_embedding, min(top_k, len(self.names)))

        results = []
        for similarity, idx in zip(similarities[0], indices[0]):
            score = max(0.0, min(100.0, ((similarity + 1) / 2) * 100))
            results.append((self.names[idx], score))

        return results

    def get_best_match(self, query_name: str) -> Tuple[str, float]:
        results = self.search_similar_names(query_name, top_k=1)
        return results[0] if results else ("", 0.0)


def validate_input(name_input: str) -> Tuple[bool, str]:
    if not name_input or not name_input.strip():
        return False, "Please enter a valid name."

    cleaned = name_input.replace(' ', '').replace('-', '').replace("'", "").replace('.', '')
    if not cleaned.isalpha():
        return False, "Name should contain only letters, spaces, hyphens, apostrophes, and periods."

    if len(name_input.strip()) < 2:
        return False, "Name must be at least 2 characters long."

    return True, ""


def display_search_results(query_name: str, results: List[Tuple[str, float]]) -> None:
    print(f"\n{'=' * 65}")
    print(f"SEARCH RESULTS FOR: '{query_name}'")
    print(f"{'=' * 65}")

    if not results:
        print("No matches found in dataset.")
        return

    best_name, best_score = results[0]
    print(f"\nBEST MATCH:")
    print(f"   Name: {best_name}")
    print(f"   Similarity Score: {best_score:.2f}/100.00")

    if len(results) > 1:
        print(f"\nTOP {len(results)} RANKED MATCHES:")
        for i, (name, score) in enumerate(results, 1):
            print(f"   {i:2d}. {name:<15} -> {score:6.2f}%")


def main():
    print("Vector-Based Name Matching System")
    print("=" * 50)
    print("Technology Stack: FAISS + Sentence-Transformers")
    print("Dataset: Phonetically similar Indian names")
    print("\nInitializing system...")

    try:
        matcher = VectorNameMatcher()
        matcher.initialize()

    except Exception as e:
        print(f"Failed to initialize system: {e}")
        return 1

    print("\n" + "=" * 50)
    print("System ready! Enter names to find similar matches.")
    print("Commands: Type 'quit', 'exit', or 'q' to stop")
    print("=" * 50 + "\n")

    while True:
        try:
            user_input = input("Enter name: ").strip()

            if user_input.lower() in ['quit', 'exit', 'q', '']:
                if user_input == '':
                    continue
                break

            is_valid, error_message = validate_input(user_input)
            if not is_valid:
                print(f"Error: {error_message}\n")
                continue

            results = matcher.search_similar_names(user_input, top_k=10)

            display_search_results(user_input, results)
            print("\n" + "-" * 65 + "\n")

        except KeyboardInterrupt:
            break

        except Exception as e:
            print(f"An error occurred: {e}")
            print("Please try again.\n")

    return 0


if __name__ == "__main__":
    exit(main())