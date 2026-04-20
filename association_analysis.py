import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import itertools

class AssociationAnalyzer:
    def __init__(self):
        self.receipts_data = None
        self.products = []
        self.receipt_groups = defaultdict(list)
        self.product_support = {}
        self.pair_support = {}
        self.lift_matrix = None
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
    
    def calculate_support(self):
        n_receipts = len(self.receipt_groups)
        
        self.product_support = defaultdict(int)
        for receipt_id, products in self.receipt_groups.items():
            for product in products:
                self.product_support[product] += 1
        
        for product in self.product_support:
            self.product_support[product] /= n_receipts
        
        self.pair_support = defaultdict(int)
        for receipt_id, products in self.receipt_groups.items():
            unique_products = list(set(products))
            for i in range(len(unique_products)):
                for j in range(i + 1, len(unique_products)):
                    pair = tuple(sorted([unique_products[i], unique_products[j]]))
                    self.pair_support[pair] += 1
        
        for pair in self.pair_support:
            self.pair_support[pair] /= n_receipts
        
        return self.product_support, self.pair_support
    
    def calculate_lift(self):
        if not self.product_support or not self.pair_support:
            self.calculate_support()
        
        n_products = len(self.products)
        self.lift_matrix = np.zeros((n_products, n_products), dtype=float)
        
        for (p1, p2), pair_support in self.pair_support.items():
            if p1 in self.product_index and p2 in self.product_index:
                i, j = self.product_index[p1], self.product_index[p2]
                p1_support = self.product_support.get(p1, 0)
                p2_support = self.product_support.get(p2, 0)
                
                if p1_support > 0 and p2_support > 0:
                    lift = pair_support / (p1_support * p2_support)
                    self.lift_matrix[i][j] = lift
                    self.lift_matrix[j][i] = lift
        
        return self.lift_matrix
    
    def calculate_confidence(self, p1, p2):
        if not self.product_support or not self.pair_support:
            self.calculate_support()
        
        pair = tuple(sorted([p1, p2]))
        pair_support = self.pair_support.get(pair, 0)
        p1_support = self.product_support.get(p1, 0)
        
        if p1_support > 0:
            return pair_support / p1_support
        return 0.0
    
    def calculate_pagerank(self, alpha=0.85, max_iter=100, tol=1e-6):
        if self.lift_matrix is None:
            self.calculate_lift()
        
        n_products = len(self.products)
        
        transition_matrix = np.zeros((n_products, n_products), dtype=float)
        for i in range(n_products):
            row_lifts = self.lift_matrix[i].copy()
            row_lifts[row_lifts <= 0] = 0
            
            row_sum = np.sum(row_lifts)
            if row_sum > 0:
                transition_matrix[i] = row_lifts / row_sum
            else:
                transition_matrix[i] = 1.0 / n_products
        
        pagerank = np.ones(n_products) / n_products
        
        for _ in range(max_iter):
            new_pagerank = alpha * np.dot(transition_matrix.T, pagerank) + (1 - alpha) / n_products
            
            if np.sum(np.abs(new_pagerank - pagerank)) < tol:
                break
            
            pagerank = new_pagerank
        
        return pagerank
    
    def identify_core_products(self, method='pagerank', top_n=5):
        if self.lift_matrix is None:
            self.calculate_lift()
        
        if method == 'pagerank':
            pagerank_scores = self.calculate_pagerank()
            product_scores = []
            for i, product in enumerate(self.products):
                product_scores.append((product, pagerank_scores[i]))
            
            product_scores.sort(key=lambda x: -x[1])
            self.core_products = [(p, score, score) for p, score in product_scores[:top_n]]
            
        elif method == 'weighted':
            product_scores = []
            for i, product in enumerate(self.products):
                total_lift = np.sum(self.lift_matrix[i])
                association_count = np.sum(self.lift_matrix[i] > 0)
                product_scores.append((product, total_lift, association_count))
            
            product_scores.sort(key=lambda x: (-x[1], -x[2]))
            self.core_products = [(p, count, strength) for p, strength, count in product_scores[:top_n]]
            
        elif method == 'count':
            product_scores = []
            for i, product in enumerate(self.products):
                association_count = np.sum(self.lift_matrix[i] > 0)
                total_lift = np.sum(self.lift_matrix[i])
                product_scores.append((product, association_count, total_lift))
            
            product_scores.sort(key=lambda x: (-x[1], -x[2]))
            self.core_products = product_scores[:top_n]
        
        return self.core_products
    
    def identify_high_value_pairs(self, top_n=10, min_lift=1.0):
        if self.lift_matrix is None:
            self.calculate_lift()
        
        pairs = []
        n_products = len(self.products)
        
        for i in range(n_products):
            for j in range(i + 1, n_products):
                lift = self.lift_matrix[i][j]
                if lift > min_lift:
                    pairs.append((self.products[i], self.products[j], lift))
        
        pairs.sort(key=lambda x: -x[2])
        
        self.high_value_pairs = pairs[:top_n]
        return self.high_value_pairs
    
    def apriori(self, min_support=0.1, min_confidence=0.5, min_lift=1.0):
        if not self.product_support:
            self.calculate_support()
        
        n_receipts = len(self.receipt_groups)
        
        frequent_itemsets = []
        
        single_items = []
        for product, support in self.product_support.items():
            if support >= min_support:
                single_items.append((frozenset([product]), support))
        
        frequent_itemsets.extend(single_items)
        
        k = 2
        current_itemsets = [itemset for itemset, _ in single_items]
        
        while current_itemsets and k <= 10:
            candidates = set()
            for i in range(len(current_itemsets)):
                for j in range(i + 1, len(current_itemsets)):
                    union = current_itemsets[i].union(current_itemsets[j])
                    if len(union) == k:
                        candidates.add(union)
            
            candidate_support = {}
            for candidate in candidates:
                count = 0
                for receipt_id, products in self.receipt_groups.items():
                    if candidate.issubset(set(products)):
                        count += 1
                support = count / n_receipts
                if support >= min_support:
                    candidate_support[candidate] = support
            
            if not candidate_support:
                break
            
            frequent_itemsets.extend([(itemset, support) for itemset, support in candidate_support.items()])
            current_itemsets = list(candidate_support.keys())
            k += 1
        
        rules = []
        for itemset, support in frequent_itemsets:
            if len(itemset) >= 2:
                items = list(itemset)
                for r in range(1, len(items)):
                    for antecedent in itertools.combinations(items, r):
                        antecedent_set = frozenset(antecedent)
                        consequent_set = itemset - antecedent_set
                        
                        if antecedent_set in self.product_support:
                            antecedent_support = self.product_support[antecedent_set]
                        else:
                            antecedent_count = 0
                            for receipt_id, products in self.receipt_groups.items():
                                if antecedent_set.issubset(set(products)):
                                    antecedent_count += 1
                            antecedent_support = antecedent_count / n_receipts
                        
                        if antecedent_support > 0:
                            confidence = support / antecedent_support
                            
                            consequent_support = 1.0
                            for product in consequent_set:
                                consequent_support *= self.product_support.get(product, 0)
                            
                            if consequent_support > 0:
                                lift = support / (antecedent_support * consequent_support)
                                
                                if confidence >= min_confidence and lift >= min_lift:
                                    rules.append({
                                        'antecedent': list(antecedent_set),
                                        'consequent': list(consequent_set),
                                        'support': support,
                                        'confidence': confidence,
                                        'lift': lift
                                    })
        
        rules.sort(key=lambda x: (-x['lift'], -x['confidence']))
        
        return {
            'frequent_itemsets': frequent_itemsets,
            'rules': rules
        }
    
    def generate_recommendation_table(self) -> pd.DataFrame:
        if not self.high_value_pairs:
            raise ValueError("请先调用 identify_high_value_pairs 方法")
        
        def get_strategy_and_tier(lift, product1, product2):
            if lift > 3:
                tier = "极强关联"
                strategies = [
                    f"【强烈推荐】将{product1}与{product2}进行捆绑销售，设置组合优惠价",
                    f"在{product1}货架旁设置{product2}专属陈列区，反之亦然",
                    f"设计买{product1}送{product2}优惠券活动，或反之",
                    f"将{product1}与{product2}作为核心套餐推广"
                ]
            elif lift > 2:
                tier = "强关联"
                strategies = [
                    f"【推荐】将{product1}与{product2}临近陈列",
                    f"考虑推出{product1}与{product2}的组合套餐",
                    f"在顾客购买{product1}时，推荐{product2}作为补充商品",
                    f"在{product1}货架上张贴{product2}的关联购买提示"
                ]
            else:
                tier = "中等关联"
                strategies = [
                    f"【建议】在{product1}附近适度展示{product2}",
                    f"观察{product1}与{product2}的关联销售趋势，定期评估",
                    f"考虑设置{product1}与{product2}的联合促销测试",
                    f"在顾客购买{product1}时，轻量推荐{product2}"
                ]
            
            return tier, strategies[0]
        
        recommendations = []
        for i, (product1, product2, lift) in enumerate(self.high_value_pairs, 1):
            confidence_1_2 = self.calculate_confidence(product1, product2)
            confidence_2_1 = self.calculate_confidence(product2, product1)
            
            pair = tuple(sorted([product1, product2]))
            support = self.pair_support.get(pair, 0)
            
            tier, strategy = get_strategy_and_tier(lift, product1, product2)
            
            recommendations.append({
                "排名": i,
                "商品A": product1,
                "商品B": product2,
                "提升度(Lift)": f"{lift:.4f}",
                "关联强度": tier,
                "支持度(Support)": f"{support:.4f}",
                "置信度(A→B)": f"{confidence_1_2:.4f}",
                "置信度(B→A)": f"{confidence_2_1:.4f}",
                "推荐策略": strategy
            })
        
        return pd.DataFrame(recommendations)
    
    def run_analysis(self, data, top_core=5, top_pairs=10, core_method='pagerank'):
        self.load_data(data)
        self.calculate_support()
        self.calculate_lift()
        core_products = self.identify_core_products(method=core_method, top_n=top_core)
        high_value_pairs = self.identify_high_value_pairs(top_n=top_pairs)
        recommendation_table = self.generate_recommendation_table()
        
        return {
            "core_products": core_products,
            "high_value_pairs": high_value_pairs,
            "recommendation_table": recommendation_table,
            "lift_matrix": self.lift_matrix,
            "products": self.products,
            "product_index": self.product_index,
            "product_support": self.product_support,
            "pair_support": self.pair_support,
            "receipt_groups": self.receipt_groups,
            "core_method": core_method
        }

if __name__ == "__main__":
    from data_generator import SalesDataGenerator
    
    generator = SalesDataGenerator(seed=42)
    df = generator.generate_receipts(num_receipts=500)
    
    analyzer = AssociationAnalyzer()
    results = analyzer.run_analysis(df, core_method='pagerank')
    
    print("=" * 80)
    print("核心引流商品（基于PageRank算法）：")
    print("=" * 80)
    for i, (product, score, _) in enumerate(results["core_products"], 1):
        print(f"{i}. {product}: PageRank得分 = {score:.6f}")
    
    print("\n" + "=" * 80)
    print("高价值捆绑组合（基于提升度Lift）：")
    print("=" * 80)
    for i, (product1, product2, lift) in enumerate(results["high_value_pairs"], 1):
        print(f"{i}. {product1} & {product2}: 提升度 = {lift:.4f}")
    
    print("\n" + "=" * 80)
    print("关联组合推荐表：")
    print("=" * 80)
    print(results["recommendation_table"].to_string(index=False))
    
    print("\n" + "=" * 80)
    print("Apriori关联规则挖掘示例：")
    print("=" * 80)
    apriori_results = analyzer.apriori(min_support=0.3, min_confidence=0.6, min_lift=1.5)
    
    print(f"\n频繁项集数量: {len(apriori_results['frequent_itemsets'])}")
    print(f"关联规则数量: {len(apriori_results['rules'])}")
    
    if apriori_results['rules']:
        print("\nTop 5 关联规则：")
        for i, rule in enumerate(apriori_results['rules'][:5], 1):
            print(f"\n  规则{i}: {rule['antecedent']} → {rule['consequent']}")
            print(f"    支持度: {rule['support']:.4f}")
            print(f"    置信度: {rule['confidence']:.4f}")
            print(f"    提升度: {rule['lift']:.4f}")
