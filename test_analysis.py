#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import unittest
import pandas as pd
import numpy as np
import os
import sys
import tempfile
import shutil

from data_generator import SalesDataGenerator
from association_analysis import AssociationAnalyzer
from network_visualization import NetworkVisualizer

class TestSalesDataGenerator(unittest.TestCase):
    def setUp(self):
        self.generator = SalesDataGenerator(seed=42)
    
    def test_generate_receipts_count(self):
        num_receipts = 100
        df = self.generator.generate_receipts(num_receipts=num_receipts)
        
        self.assertEqual(df["小票ID"].nunique(), num_receipts)
        self.assertGreater(len(df), num_receipts)
    
    def test_strong_associations_present(self):
        df = self.generator.generate_receipts(num_receipts=500)
        
        receipt_groups = {}
        for _, row in df.iterrows():
            receipt_id = row["小票ID"]
            product = row["商品名称"]
            if receipt_id not in receipt_groups:
                receipt_groups[receipt_id] = set()
            receipt_groups[receipt_id].add(product)
        
        for association, expected_prob in self.generator.strong_associations:
            co_occurrence_count = 0
            for receipt_id, products in receipt_groups.items():
                if all(p in products for p in association):
                    co_occurrence_count += 1
            
            actual_prob = co_occurrence_count / len(receipt_groups)
            
            tolerance = 0.15
            self.assertAlmostEqual(actual_prob, expected_prob, delta=tolerance,
                                  msg=f"组合 {association} 的实际出现概率 {actual_prob:.2f} 与预期 {expected_prob:.2f} 相差过大")
    
    def test_save_to_csv(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            temp_path = f.name
        
        try:
            df = self.generator.generate_receipts(num_receipts=100)
            saved_df = self.generator.save_to_csv(temp_path)
            
            self.assertTrue(os.path.exists(temp_path))
            
            loaded_df = pd.read_csv(temp_path, encoding='utf-8-sig')
            self.assertEqual(len(loaded_df), len(df))
            self.assertEqual(loaded_df["小票ID"].nunique(), df["小票ID"].nunique())
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

class TestAssociationAnalyzer(unittest.TestCase):
    def setUp(self):
        self.generator = SalesDataGenerator(seed=42)
        self.df = self.generator.generate_receipts(num_receipts=500)
        self.analyzer = AssociationAnalyzer()
    
    def test_load_data(self):
        self.analyzer.load_data(self.df)
        
        self.assertIsNotNone(self.analyzer.receipts_data)
        self.assertGreater(len(self.analyzer.products), 0)
        self.assertGreater(len(self.analyzer.receipt_groups), 0)
    
    def test_calculate_association_strength(self):
        self.analyzer.load_data(self.df)
        matrix = self.analyzer.calculate_association_strength()
        
        n_products = len(self.analyzer.products)
        self.assertEqual(matrix.shape, (n_products, n_products))
        
        self.assertTrue(np.allclose(matrix, matrix.T))
        
        self.assertTrue(np.all(matrix >= 0))
        self.assertTrue(np.all(matrix <= 1))
        
        self.assertTrue(np.allclose(np.diag(matrix), 0))
    
    def test_strong_associations_have_high_strength(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_association_strength()
        
        product_index = self.analyzer.product_index
        matrix = self.analyzer.association_matrix
        
        for association, _ in self.generator.strong_associations:
            for i in range(len(association)):
                for j in range(i + 1, len(association)):
                    p1, p2 = association[i], association[j]
                    idx1, idx2 = product_index[p1], product_index[p2]
                    strength = matrix[idx1][idx2]
                    
                    self.assertGreater(strength, 0.3,
                                      msg=f"强关联商品对 {p1} & {p2} 的关联强度 {strength:.4f} 过低")
    
    def test_identify_core_products(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_association_strength()
        
        core_products = self.analyzer.identify_core_products(top_n=5)
        
        self.assertEqual(len(core_products), 5)
        
        for product, count, strength in core_products:
            self.assertIn(product, self.analyzer.products)
            self.assertGreater(count, 0)
            self.assertGreater(strength, 0)
        
        counts = [p[1] for p in core_products]
        self.assertEqual(counts, sorted(counts, reverse=True),
                        msg="核心商品应按关联数量降序排列")
    
    def test_identify_high_value_pairs(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_association_strength()
        
        high_value_pairs = self.analyzer.identify_high_value_pairs(top_n=10)
        
        self.assertEqual(len(high_value_pairs), 10)
        
        for p1, p2, strength in high_value_pairs:
            self.assertIn(p1, self.analyzer.products)
            self.assertIn(p2, self.analyzer.products)
            self.assertNotEqual(p1, p2)
            self.assertGreater(strength, 0)
        
        strengths = [p[2] for p in high_value_pairs]
        self.assertEqual(strengths, sorted(strengths, reverse=True),
                        msg="高价值组合应按关联强度降序排列")
    
    def test_generate_recommendation_table(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_association_strength()
        self.analyzer.identify_high_value_pairs(top_n=10)
        
        recommendation_table = self.analyzer.generate_recommendation_table()
        
        self.assertIsInstance(recommendation_table, pd.DataFrame)
        self.assertEqual(len(recommendation_table), 10)
        
        expected_columns = ["排名", "商品A", "商品B", "关联强度", "推荐策略"]
        for col in expected_columns:
            self.assertIn(col, recommendation_table.columns)
    
    def test_run_analysis(self):
        results = self.analyzer.run_analysis(self.df, top_core=5, top_pairs=10)
        
        expected_keys = ["core_products", "high_value_pairs", "recommendation_table",
                        "association_matrix", "products", "product_index", "receipt_groups"]
        for key in expected_keys:
            self.assertIn(key, results)
        
        self.assertEqual(len(results["core_products"]), 5)
        self.assertEqual(len(results["high_value_pairs"]), 10)

class TestNetworkVisualizer(unittest.TestCase):
    def setUp(self):
        self.generator = SalesDataGenerator(seed=42)
        self.df = self.generator.generate_receipts(num_receipts=500)
        
        self.analyzer = AssociationAnalyzer()
        self.results = self.analyzer.run_analysis(self.df)
        
        self.visualizer = NetworkVisualizer()
    
    def test_initialize_graph(self):
        graph = self.visualizer.initialize_graph(
            self.results["products"],
            self.results["association_matrix"],
            self.results["product_index"]
        )
        
        self.assertIsNotNone(graph)
        self.assertEqual(len(graph.nodes()), len(self.results["products"]))
        
        n_products = len(self.results["products"])
        matrix = self.results["association_matrix"]
        expected_edges = np.sum(matrix > 0) // 2
        self.assertEqual(len(graph.edges()), expected_edges)
    
    def test_set_highlight_items(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["association_matrix"],
            self.results["product_index"]
        )
        
        self.visualizer.set_highlight_items(
            self.results["core_products"],
            self.results["high_value_pairs"]
        )
        
        self.assertEqual(self.visualizer.core_products, self.results["core_products"])
        self.assertEqual(self.visualizer.high_value_pairs, self.results["high_value_pairs"])
    
    def test_generate_network_plot(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["association_matrix"],
            self.results["product_index"]
        )
        self.visualizer.set_highlight_items(
            self.results["core_products"],
            self.results["high_value_pairs"]
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.png', delete=False) as f:
            temp_path = f.name
        
        try:
            fig = self.visualizer.generate_network_plot(
                title="测试网络图",
                save_path=temp_path,
                show_plot=False
            )
            
            self.assertIsNotNone(fig)
            self.assertTrue(os.path.exists(temp_path))
            self.assertGreater(os.path.getsize(temp_path), 0)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    def test_generate_summary_report(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["association_matrix"],
            self.results["product_index"]
        )
        self.visualizer.set_highlight_items(
            self.results["core_products"],
            self.results["high_value_pairs"]
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            temp_path = f.name
        
        try:
            report = self.visualizer.generate_summary_report(output_path=temp_path)
            
            self.assertIsInstance(report, str)
            self.assertGreater(len(report), 0)
            
            self.assertIn("核心引流商品", report)
            self.assertIn("高价值捆绑组合", report)
            self.assertIn("网络图说明", report)
            
            self.assertTrue(os.path.exists(temp_path))
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

class TestIntegration(unittest.TestCase):
    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            generator = SalesDataGenerator(seed=42)
            df = generator.generate_receipts(num_receipts=500)
            
            data_path = os.path.join(temp_dir, "sales_data.csv")
            df.to_csv(data_path, index=False, encoding='utf-8-sig')
            
            analyzer = AssociationAnalyzer()
            results = analyzer.run_analysis(data_path)
            
            visualizer = NetworkVisualizer()
            visualizer.initialize_graph(
                results["products"],
                results["association_matrix"],
                results["product_index"]
            )
            visualizer.set_highlight_items(
                results["core_products"],
                results["high_value_pairs"]
            )
            
            network_path = os.path.join(temp_dir, "network.png")
            visualizer.generate_network_plot(
                save_path=network_path,
                show_plot=False
            )
            
            report_path = os.path.join(temp_dir, "report.txt")
            visualizer.generate_summary_report(output_path=report_path)
            
            rec_path = os.path.join(temp_dir, "recommendations.csv")
            results["recommendation_table"].to_csv(rec_path, index=False, encoding='utf-8-sig')
            
            self.assertTrue(os.path.exists(data_path))
            self.assertTrue(os.path.exists(network_path))
            self.assertTrue(os.path.exists(report_path))
            self.assertTrue(os.path.exists(rec_path))
            
            self.assertGreater(os.path.getsize(data_path), 0)
            self.assertGreater(os.path.getsize(network_path), 0)
            self.assertGreater(os.path.getsize(report_path), 0)
            self.assertGreater(os.path.getsize(rec_path), 0)
    
    def test_strong_associations_detection(self):
        generator = SalesDataGenerator(seed=42)
        df = generator.generate_receipts(num_receipts=500)
        
        analyzer = AssociationAnalyzer()
        results = analyzer.run_analysis(df)
        
        high_value_pairs = results["high_value_pairs"]
        pair_set = set()
        for p1, p2, _ in high_value_pairs:
            pair_set.add(frozenset([p1, p2]))
        
        detected_strong_pairs = 0
        for association, _ in generator.strong_associations:
            for i in range(len(association)):
                for j in range(i + 1, len(association)):
                    pair = frozenset([association[i], association[j]])
                    if pair in pair_set:
                        detected_strong_pairs += 1
        
        total_strong_pairs = sum(len(a) * (len(a) - 1) // 2 for a, _ in generator.strong_associations)
        
        detection_rate = detected_strong_pairs / total_strong_pairs
        self.assertGreater(detection_rate, 0.5,
                          msg=f"强关联商品对检测率 {detection_rate:.2%} 过低，期望至少 50%")

def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestSalesDataGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestAssociationAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestNetworkVisualizer))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result

if __name__ == "__main__":
    print("=" * 80)
    print("商品关联分析工具测试套件")
    print("=" * 80)
    print()
    
    result = run_tests()
    
    print()
    print("=" * 80)
    print("测试结果汇总")
    print("=" * 80)
    print(f"  运行测试数: {result.testsRun}")
    print(f"  成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败: {len(result.failures)}")
    print(f"  错误: {len(result.errors)}")
    
    if result.failures:
        print("\n  失败的测试:")
        for test, traceback in result.failures:
            print(f"    - {test}")
    
    if result.errors:
        print("\n  错误的测试:")
        for test, traceback in result.errors:
            print(f"    - {test}")
    
    if result.wasSuccessful():
        print("\n  ✓ 所有测试通过！")
    else:
        print("\n  ✗ 部分测试失败，请检查错误信息")
    
    sys.exit(0 if result.wasSuccessful() else 1)
