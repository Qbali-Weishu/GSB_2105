import random
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Set
from collections import defaultdict

class SalesDataGenerator:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        
        self.products = [
            "牛奶", "面包", "鸡蛋", "黄油", "奶酪",
            "咖啡", "茶", "果汁", "矿泉水", "可乐",
            "薯片", "饼干", "巧克力", "糖果", "坚果",
            "苹果", "香蕉", "橙子", "西瓜", "牛肉"
        ]
        
        self.base_probabilities = {
            "牛奶": 0.35, "面包": 0.30, "鸡蛋": 0.32, "黄油": 0.18, "奶酪": 0.15,
            "咖啡": 0.28, "茶": 0.22, "果汁": 0.20, "矿泉水": 0.25, "可乐": 0.20,
            "薯片": 0.22, "饼干": 0.25, "巧克力": 0.18, "糖果": 0.15, "坚果": 0.12,
            "苹果": 0.20, "香蕉": 0.18, "橙子": 0.16, "西瓜": 0.10, "牛肉": 0.12
        }
        
        self.strong_associations = [
            (["牛奶", "面包", "鸡蛋"], 0.55),
            (["咖啡", "饼干", "巧克力"], 0.50),
            (["苹果", "香蕉", "橙子"], 0.45),
        ]
        
        self.association_map = self._build_association_map()
        
        self.receipts_data = []
    
    def _build_association_map(self) -> Dict[str, List[Tuple[str, float]]]:
        association_map = defaultdict(list)
        for association, probability in self.strong_associations:
            for i in range(len(association)):
                for j in range(len(association)):
                    if i != j:
                        noise = np.random.uniform(-0.08, 0.08)
                        adjusted_prob = max(0.30, min(0.65, probability + noise))
                        association_map[association[i]].append((association[j], adjusted_prob))
        
        return association_map
    
    def generate_receipt(self, receipt_id: int) -> List[Tuple[int, str]]:
        receipt_items = []
        num_items = random.randint(2, 7)
        
        selected_products = set()
        
        for association, base_cond_prob in self.strong_associations:
            trigger_prob = 0.30 + np.random.uniform(-0.05, 0.05)
            if random.random() < trigger_prob:
                first_product = random.choice(association)
                if first_product not in selected_products:
                    selected_products.add(first_product)
                    receipt_items.append((receipt_id, first_product))
                
                for product in association:
                    if product != first_product and product not in selected_products:
                        noise = np.random.uniform(-0.10, 0.10)
                        cond_prob = max(0.30, min(0.70, base_cond_prob + noise))
                        if random.random() < cond_prob:
                            selected_products.add(product)
                            receipt_items.append((receipt_id, product))
        
        remaining_items = num_items - len(receipt_items)
        if remaining_items > 0:
            available_for_selection = []
            
            for product in selected_products:
                if product in self.association_map:
                    for assoc_product, prob in self.association_map[product]:
                        if assoc_product not in selected_products:
                            weight = int(prob * 30)
                            available_for_selection.extend([assoc_product] * weight)
            
            other_products = [p for p in self.products if p not in selected_products]
            for product in other_products:
                base_prob = self.base_probabilities.get(product, 0.15)
                weight = int(base_prob * 100)
                available_for_selection.extend([product] * max(1, weight))
            
            if available_for_selection:
                for _ in range(remaining_items):
                    if not available_for_selection:
                        break
                    next_product = random.choice(available_for_selection)
                    if next_product not in selected_products:
                        selected_products.add(next_product)
                        receipt_items.append((receipt_id, next_product))
                        available_for_selection = [p for p in available_for_selection if p != next_product]
        
        return receipt_items
    
    def generate_receipts(self, num_receipts: int = 2000) -> pd.DataFrame:
        all_items = []
        for receipt_id in range(1, num_receipts + 1):
            receipt_items = self.generate_receipt(receipt_id)
            all_items.extend(receipt_items)
        
        self.receipts_data = all_items
        
        df = pd.DataFrame(all_items, columns=["小票ID", "商品名称"])
        
        product_counts = df["商品名称"].value_counts()
        min_count = int(num_receipts * 0.02)
        low_freq_products = product_counts[product_counts < min_count].index.tolist()
        
        if low_freq_products:
            print(f"警告: 以下商品出现频率过低 (<{min_count}次)，将手动补充: {low_freq_products}")
            for product in low_freq_products:
                current_count = product_counts.get(product, 0)
                needed = min_count - current_count
                for _ in range(needed):
                    target_receipt = random.randint(1, num_receipts)
                    all_items.append((target_receipt, product))
            
            df = pd.DataFrame(all_items, columns=["小票ID", "商品名称"])
        
        all_products_in_data = set(df["商品名称"].unique())
        missing_products = set(self.products) - all_products_in_data
        
        if missing_products:
            print(f"警告: 以下商品未在数据中出现，将手动添加: {missing_products}")
            for product in missing_products:
                for _ in range(min_count):
                    target_receipt = random.randint(1, num_receipts)
                    all_items.append((target_receipt, product))
            
            df = pd.DataFrame(all_items, columns=["小票ID", "商品名称"])
        
        return df
    
    def save_to_csv(self, filename: str = "sales_data.csv"):
        if not self.receipts_data:
            raise ValueError("没有生成数据，请先调用 generate_receipts 方法")
        
        df = pd.DataFrame(self.receipts_data, columns=["小票ID", "商品名称"])
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"销售数据已保存到 {filename}")
        print(f"共生成 {df['小票ID'].nunique()} 张小票，{len(df)} 条商品记录")
        print(f"\n商品出现频率：")
        product_counts = df["商品名称"].value_counts()
        for product, count in product_counts.items():
            print(f"  {product}: {count}次 ({count/df['小票ID'].nunique()*100:.1f}%)")
        print(f"\n强关联商品组合设置（带随机噪声）：")
        for i, (products, prob) in enumerate(self.strong_associations, 1):
            print(f"  组合{i}: {', '.join(products)} (基础关联概率: {prob*100}%, 实际范围: {(prob-0.1)*100:.0f}%-{(prob+0.1)*100:.0f}%)")
        
        return df

if __name__ == "__main__":
    generator = SalesDataGenerator(seed=42)
    df = generator.generate_receipts(num_receipts=2000)
    generator.save_to_csv("sales_data.csv")
    
    print("\n数据示例：")
    print(df.head(20))
