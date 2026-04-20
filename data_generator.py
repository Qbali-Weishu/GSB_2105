import random
import pandas as pd
from typing import List, Tuple, Dict

class SalesDataGenerator:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        
        self.products = [
            "牛奶", "面包", "鸡蛋", "黄油", "奶酪",
            "咖啡", "茶", "果汁", "矿泉水", "可乐",
            "薯片", "饼干", "巧克力", "糖果", "坚果",
            "洗发水", "沐浴露", "牙膏", "牙刷", "纸巾",
            "苹果", "香蕉", "橙子", "葡萄", "西瓜",
            "鸡肉", "牛肉", "猪肉", "鱼肉", "虾",
            "大米", "面条", "面粉", "食用油", "盐",
            "酱油", "醋", "料酒", "白糖", "鸡精"
        ]
        
        self.strong_associations = [
            (["牛奶", "面包", "鸡蛋"], 0.85),
            (["咖啡", "饼干", "巧克力"], 0.80),
            (["苹果", "香蕉", "橙子"], 0.75),
            (["洗发水", "沐浴露", "牙膏"], 0.70),
            (["鸡肉", "牛肉", "猪肉"], 0.65),
        ]
        
        self.receipts_data = []
        
    def generate_receipt(self, receipt_id: int) -> List[Tuple[int, str]]:
        receipt_items = []
        num_items = random.randint(2, 8)
        
        for association, probability in self.strong_associations:
            if random.random() < probability:
                for product in association:
                    if product not in [item[1] for item in receipt_items]:
                        receipt_items.append((receipt_id, product))
        
        remaining_items = num_items - len(receipt_items)
        if remaining_items > 0:
            available_products = [p for p in self.products if p not in [item[1] for item in receipt_items]]
            selected_products = random.sample(available_products, min(remaining_items, len(available_products)))
            for product in selected_products:
                receipt_items.append((receipt_id, product))
        
        return receipt_items
    
    def generate_receipts(self, num_receipts: int = 500) -> pd.DataFrame:
        all_items = []
        for receipt_id in range(1, num_receipts + 1):
            receipt_items = self.generate_receipt(receipt_id)
            all_items.extend(receipt_items)
        
        self.receipts_data = all_items
        
        df = pd.DataFrame(all_items, columns=["小票ID", "商品名称"])
        return df
    
    def save_to_csv(self, filename: str = "sales_data.csv"):
        if not self.receipts_data:
            raise ValueError("没有生成数据，请先调用 generate_receipts 方法")
        
        df = pd.DataFrame(self.receipts_data, columns=["小票ID", "商品名称"])
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"销售数据已保存到 {filename}")
        print(f"共生成 {df['小票ID'].nunique()} 张小票，{len(df)} 条商品记录")
        print(f"\n强关联商品组合设置：")
        for i, (products, prob) in enumerate(self.strong_associations, 1):
            print(f"  组合{i}: {', '.join(products)} (关联概率: {prob*100}%)")
        
        return df

if __name__ == "__main__":
    generator = SalesDataGenerator(seed=42)
    df = generator.generate_receipts(num_receipts=500)
    generator.save_to_csv("sales_data.csv")
    
    print("\n数据示例：")
    print(df.head(20))
