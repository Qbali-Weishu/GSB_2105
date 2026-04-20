import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict

class AssociationAnalyzer:
    def __init__(self):
        self.receipts_data = None
        self.products = []
        self.receipt_groups = defaultdict(list)
        self.association_matrix = None
        self.product_index = {}
        self.core_products = []
        self.high_value_pairs = []
        
    def load_data(self, data):
        if isinstance(data, str):
            self.receipts_data = pd.read_csv(data, encoding='utf-8-sig')
        elif isinstance(data, pd.DataFrame):
            self.receipts_data = data.copy()
        else:
            raise ValueError("数据格式不支持，请提供CSV文件路径或DataFrame")
        
        self.receipt_groups = defaultdict(list)
        for _, row in self.receipts_data.iterrows():
            self.receipt_groups[row["小票ID"]].append(row["商品名称"])
        
        self.products = sorted(self.receipts_data["商品名称"].unique())
        self.product_index = {product: i for i, product in enumerate(self.products)}
        
        return self
    
    def calculate_association_strength(self) -> np.ndarray:
        n_products = len(self.products)
        co_occurrence = np.zeros((n_products, n_products), dtype=int)
        product_counts = np.zeros(n_products, dtype=int)
        
        for receipt_id, products_in_receipt in self.receipt_groups.items():
            product_indices = [self.product_index[p] for p in products_in_receipt]
            
            for idx in product_indices:
                product_counts[idx] += 1
            
            for i in range(len(product_indices)):
                for j in range(i + 1, len(product_indices)):
                    idx1, idx2 = product_indices[i], product_indices[j]
                    co_occurrence[idx1][idx2] += 1
                    co_occurrence[idx2][idx1] += 1
        
        n_receipts = len(self.receipt_groups)
        self.association_matrix = np.zeros((n_products, n_products), dtype=float)
        
        for i in range(n_products):
            for j in range(i + 1, n_products):
                if co_occurrence[i][j] > 0:
                    support = co_occurrence[i][j] / n_receipts
                    
                    if product_counts[i] > 0 and product_counts[j] > 0:
                        confidence_i_j = co_occurrence[i][j] / product_counts[i]
                        confidence_j_i = co_occurrence[i][j] / product_counts[j]
                        
                        support_i = product_counts[i] / n_receipts
                        support_j = product_counts[j] / n_receipts
                        if support_i > 0 and support_j > 0:
                            lift = support / (support_i * support_j)
                        else:
                            lift = 0.0
                        
                        strength = (support + confidence_i_j + confidence_j_i + min(lift, 3.0) / 3.0) / 4.0
                        
                        self.association_matrix[i][j] = strength
                        self.association_matrix[j][i] = strength
        
        return self.association_matrix
    
    def identify_core_products(self, top_n: int = 5) -> List[Tuple[str, int, float]]:
        if self.association_matrix is None:
            raise ValueError("请先调用 calculate_association_strength 方法")
        
        product_association_counts = []
        for i, product in enumerate(self.products):
            associated_count = np.sum(self.association_matrix[i] > 0)
            total_strength = np.sum(self.association_matrix[i])
            product_association_counts.append((product, associated_count, total_strength))
        
        product_association_counts.sort(key=lambda x: (-x[1], -x[2]))
        
        self.core_products = product_association_counts[:top_n]
        return self.core_products
    
    def identify_high_value_pairs(self, top_n: int = 10) -> List[Tuple[str, str, float]]:
        if self.association_matrix is None:
            raise ValueError("请先调用 calculate_association_strength 方法")
        
        pairs = []
        n_products = len(self.products)
        
        for i in range(n_products):
            for j in range(i + 1, n_products):
                if self.association_matrix[i][j] > 0:
                    pairs.append((
                        self.products[i],
                        self.products[j],
                        self.association_matrix[i][j]
                    ))
        
        pairs.sort(key=lambda x: -x[2])
        
        self.high_value_pairs = pairs[:top_n]
        return self.high_value_pairs
    
    def generate_recommendation_table(self) -> pd.DataFrame:
        if not self.high_value_pairs:
            raise ValueError("请先调用 identify_high_value_pairs 方法")
        
        recommendations = []
        for i, (product1, product2, strength) in enumerate(self.high_value_pairs, 1):
            recommendations.append({
                "排名": i,
                "商品A": product1,
                "商品B": product2,
                "关联强度": f"{strength:.4f}",
                "推荐策略": f"将{product1}与{product2}捆绑销售，或在{product1}附近陈列{product2}"
            })
        
        return pd.DataFrame(recommendations)
    
    def run_analysis(self, data, top_core: int = 5, top_pairs: int = 10) -> Dict:
        self.load_data(data)
        self.calculate_association_strength()
        core_products = self.identify_core_products(top_core)
        high_value_pairs = self.identify_high_value_pairs(top_pairs)
        recommendation_table = self.generate_recommendation_table()
        
        return {
            "core_products": core_products,
            "high_value_pairs": high_value_pairs,
            "recommendation_table": recommendation_table,
            "association_matrix": self.association_matrix,
            "products": self.products,
            "product_index": self.product_index,
            "receipt_groups": self.receipt_groups
        }

if __name__ == "__main__":
    from data_generator import SalesDataGenerator
    
    generator = SalesDataGenerator(seed=42)
    df = generator.generate_receipts(num_receipts=500)
    
    analyzer = AssociationAnalyzer()
    results = analyzer.run_analysis(df)
    
    print("=" * 80)
    print("核心引流商品（与其他商品关联最多的商品）：")
    print("=" * 80)
    for i, (product, count, strength) in enumerate(results["core_products"], 1):
        print(f"{i}. {product}: 关联商品数 = {count}, 总关联强度 = {strength:.4f}")
    
    print("\n" + "=" * 80)
    print("高价值捆绑组合（关联强度最高的商品对）：")
    print("=" * 80)
    for i, (product1, product2, strength) in enumerate(results["high_value_pairs"], 1):
        print(f"{i}. {product1} & {product2}: 关联强度 = {strength:.4f}")
    
    print("\n" + "=" * 80)
    print("关联组合推荐表：")
    print("=" * 80)
    print(results["recommendation_table"].to_string(index=False))
