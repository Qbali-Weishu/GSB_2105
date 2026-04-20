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
    
    def test_all_products_present(self):
        df = self.generator.generate_receipts(num_receipts=1000)
        unique_products_in_data = set(df["商品名称"].unique())
        all_products = set(self.generator.products)
        
        missing_products = all_products - unique_products_in_data
        
        if missing_products:
            print(f"警告: 以下商品未在数据中出现: {missing_products}")
            print("可能需要增加小票数量或调整生成逻辑")
        
        self.assertLess(len(missing_products), len(all_products) * 0.2,
                       msg="超过20%的商品未在数据中出现")
    
    def test_strong_associations_present(self):
        df = self.generator.generate_receipts(num_receipts=500)
        
        analyzer = AssociationAnalyzer()
        analyzer.load_data(df)
        analyzer.calculate_support()
        analyzer.calculate_lift()
        
        product_index = analyzer.product_index
        lift_matrix = analyzer.lift_matrix
        
        for association, _ in self.generator.strong_associations:
            for i in range(len(association)):
                for j in range(i + 1, len(association)):
                    p1, p2 = association[i], association[j]
                    if p1 in product_index and p2 in product_index:
                        idx1, idx2 = product_index[p1], product_index[p2]
                        lift = lift_matrix[idx1][idx2]
                        
                        self.assertGreater(lift, 1.0,
                                          msg=f"强关联商品对 {p1} & {p2} 的提升度 {lift:.4f} 应大于 1")
    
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
    
    def test_calculate_support(self):
        self.analyzer.load_data(self.df)
        product_support, pair_support = self.analyzer.calculate_support()
        
        self.assertGreater(len(product_support), 0)
        self.assertGreater(len(pair_support), 0)
        
        for product, support in product_support.items():
            self.assertGreaterEqual(support, 0)
            self.assertLessEqual(support, 1)
        
        for pair, support in pair_support.items():
            self.assertGreaterEqual(support, 0)
            self.assertLessEqual(support, 1)
    
    def test_calculate_lift(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        lift_matrix = self.analyzer.calculate_lift()
        
        n_products = len(self.analyzer.products)
        self.assertEqual(lift_matrix.shape, (n_products, n_products))
        
        self.assertTrue(np.allclose(lift_matrix, lift_matrix.T))
        
        self.assertTrue(np.all(lift_matrix >= 0))
        
        self.assertTrue(np.allclose(np.diag(lift_matrix), 0))
    
    def test_lift_interpretation(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        self.analyzer.calculate_lift()
        
        product_index = self.analyzer.product_index
        lift_matrix = self.analyzer.lift_matrix
        
        for association, _ in self.generator.strong_associations:
            for i in range(len(association)):
                for j in range(i + 1, len(association)):
                    p1, p2 = association[i], association[j]
                    if p1 in product_index and p2 in product_index:
                        idx1, idx2 = product_index[p1], product_index[p2]
                        lift = lift_matrix[idx1][idx2]
                        
                        self.assertGreater(lift, 1.0,
                                          msg=f"强关联商品对 {p1} & {p2} 的提升度 {lift:.4f} 应大于 1")
    
    def test_calculate_pagerank(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        self.analyzer.calculate_lift()
        
        pagerank_scores = self.analyzer.calculate_pagerank()
        
        n_products = len(self.analyzer.products)
        self.assertEqual(len(pagerank_scores), n_products)
        
        self.assertAlmostEqual(np.sum(pagerank_scores), 1.0, places=5)
        
        self.assertTrue(np.all(pagerank_scores > 0))
    
    def test_identify_core_products_pagerank(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        self.analyzer.calculate_lift()
        
        core_products = self.analyzer.identify_core_products(method='pagerank', top_n=5)
        
        self.assertEqual(len(core_products), 5)
        
        for product, score, _ in core_products:
            self.assertIn(product, self.analyzer.products)
            self.assertGreater(score, 0)
        
        scores = [p[1] for p in core_products]
        self.assertEqual(scores, sorted(scores, reverse=True),
                        msg="核心商品应按PageRank得分降序排列")
    
    def test_identify_core_products_weighted(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        self.analyzer.calculate_lift()
        
        core_products = self.analyzer.identify_core_products(method='weighted', top_n=5)
        
        self.assertEqual(len(core_products), 5)
        
        for product, count, strength in core_products:
            self.assertIn(product, self.analyzer.products)
            self.assertGreater(strength, 0)
    
    def test_identify_high_value_pairs(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        self.analyzer.calculate_lift()
        
        high_value_pairs = self.analyzer.identify_high_value_pairs(top_n=10, min_lift=1.0)
        
        self.assertEqual(len(high_value_pairs), 10)
        
        for p1, p2, lift in high_value_pairs:
            self.assertIn(p1, self.analyzer.products)
            self.assertIn(p2, self.analyzer.products)
            self.assertNotEqual(p1, p2)
            self.assertGreater(lift, 1.0)
        
        lifts = [p[2] for p in high_value_pairs]
        self.assertEqual(lifts, sorted(lifts, reverse=True),
                        msg="高价值组合应按提升度降序排列")
    
    def test_apriori_algorithm(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        
        apriori_results = self.analyzer.apriori(
            min_support=0.2, 
            min_confidence=0.5, 
            min_lift=1.0
        )
        
        self.assertIn('frequent_itemsets', apriori_results)
        self.assertIn('rules', apriori_results)
        
        self.assertGreater(len(apriori_results['frequent_itemsets']), 0)
        
        for rule in apriori_results['rules']:
            self.assertIn('antecedent', rule)
            self.assertIn('consequent', rule)
            self.assertIn('support', rule)
            self.assertIn('confidence', rule)
            self.assertIn('lift', rule)
            
            self.assertGreater(rule['lift'], 1.0)
    
    def test_generate_recommendation_table(self):
        self.analyzer.load_data(self.df)
        self.analyzer.calculate_support()
        self.analyzer.calculate_lift()
        self.analyzer.identify_high_value_pairs(top_n=10)
        
        recommendation_table = self.analyzer.generate_recommendation_table()
        
        self.assertIsInstance(recommendation_table, pd.DataFrame)
        self.assertEqual(len(recommendation_table), 10)
        
        expected_columns = ["排名", "商品A", "商品B", "提升度(Lift)", 
                           "支持度(Support)", "置信度(A→B)", "置信度(B→A)", "推荐策略"]
        for col in expected_columns:
            self.assertIn(col, recommendation_table.columns)
    
    def test_run_analysis(self):
        results = self.analyzer.run_analysis(self.df, top_core=5, top_pairs=10, core_method='pagerank')
        
        expected_keys = ["core_products", "high_value_pairs", "recommendation_table",
                        "lift_matrix", "products", "product_index", "product_support",
                        "pair_support", "receipt_groups", "core_method"]
        for key in expected_keys:
            self.assertIn(key, results)
        
        self.assertEqual(len(results["core_products"]), 5)
        self.assertEqual(len(results["high_value_pairs"]), 10)
        self.assertEqual(results["core_method"], 'pagerank')

class TestNetworkVisualizer(unittest.TestCase):
    def setUp(self):
        self.generator = SalesDataGenerator(seed=42)
        self.df = self.generator.generate_receipts(num_receipts=500)
        
        self.analyzer = AssociationAnalyzer()
        self.results = self.analyzer.run_analysis(self.df, core_method='pagerank')
        
        self.visualizer = NetworkVisualizer()
    
    def test_initialize_graph(self):
        graph = self.visualizer.initialize_graph(
            self.results["products"],
            self.results["lift_matrix"],
            self.results["product_index"],
            min_lift_threshold=1.0
        )
        
        self.assertIsNotNone(graph)
        self.assertEqual(len(graph.nodes()), len(self.results["products"]))
    
    def test_filter_graph_by_lift(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["lift_matrix"],
            self.results["product_index"],
            min_lift_threshold=1.0
        )
        
        initial_edges = len(self.visualizer.graph.edges())
        
        self.visualizer.filter_graph_by_lift(min_lift=1.5, top_n_edges=30)
        
        filtered_edges = len(self.visualizer.graph.edges())
        
        self.assertLessEqual(filtered_edges, initial_edges)
        self.assertLessEqual(filtered_edges, 30)
    
    def test_set_highlight_items(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["lift_matrix"],
            self.results["product_index"],
            min_lift_threshold=1.0
        )
        
        self.visualizer.set_highlight_items(
            self.results["core_products"],
            self.results["high_value_pairs"]
        )
        
        self.assertEqual(self.visualizer.core_products, self.results["core_products"])
        self.assertEqual(self.visualizer.high_value_pairs, self.results["high_value_pairs"])
    
    def test_generate_network_plot_save(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["lift_matrix"],
            self.results["product_index"],
            min_lift_threshold=1.0
        )
        self.visualizer.set_highlight_items(
            self.results["core_products"],
            self.results["high_value_pairs"]
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.png', delete=False) as f:
            temp_path = f.name
        html_path = temp_path.replace('.png', '.html')
        
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            fig = self.visualizer.generate_network_plot(
                title="测试网络图",
                save_path=temp_path,
                show_plot=False,
                min_lift_for_display=1.2,
                top_edges=50,
                enable_hover=False
            )
            
            self.assertIsNotNone(fig)
            
            file_exists = os.path.exists(temp_path) or os.path.exists(html_path)
            self.assertTrue(file_exists, "PNG或HTML文件应该存在")
            
            if os.path.exists(temp_path):
                self.assertGreater(os.path.getsize(temp_path), 0)
            elif os.path.exists(html_path):
                self.assertGreater(os.path.getsize(html_path), 0)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            if os.path.exists(html_path):
                os.remove(html_path)
    
    def test_generate_summary_report(self):
        self.visualizer.initialize_graph(
            self.results["products"],
            self.results["lift_matrix"],
            self.results["product_index"],
            min_lift_threshold=1.0
        )
        self.visualizer.set_highlight_items(
            self.results["core_products"],
            self.results["high_value_pairs"]
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            temp_path = f.name
        
        try:
            report = self.visualizer.generate_summary_report(
                output_path=temp_path,
                core_method='pagerank'
            )
            
            self.assertIsInstance(report, str)
            self.assertGreater(len(report), 0)
            
            self.assertIn("核心引流商品", report)
            self.assertIn("高价值捆绑组合", report)
            self.assertIn("提升度", report)
            self.assertIn("PageRank", report)
            
            self.assertTrue(os.path.exists(temp_path))
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

class TestIntegration(unittest.TestCase):
    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            generator = SalesDataGenerator(seed=42)
            df = generator.generate_receipts(num_receipts=500)
            
            unique_products = df["商品名称"].unique()
            self.assertGreater(len(unique_products), 0)
            
            data_path = os.path.join(temp_dir, "sales_data.csv")
            df.to_csv(data_path, index=False, encoding='utf-8-sig')
            
            analyzer = AssociationAnalyzer()
            results = analyzer.run_analysis(data_path, core_method='pagerank')
            
            self.assertGreater(len(results["core_products"]), 0)
            self.assertGreater(len(results["high_value_pairs"]), 0)
            
            visualizer = NetworkVisualizer()
            visualizer.initialize_graph(
                results["products"],
                results["lift_matrix"],
                results["product_index"],
                min_lift_threshold=1.0
            )
            visualizer.set_highlight_items(
                results["core_products"],
                results["high_value_pairs"]
            )
            
            network_path = os.path.join(temp_dir, "network.png")
            network_path_html = os.path.join(temp_dir, "network.html")
            fig = visualizer.generate_network_plot(
                title="测试网络图",
                save_path=network_path,
                show_plot=False,
                min_lift_for_display=1.2,
                top_edges=50
            )
            
            report_path = os.path.join(temp_dir, "report.txt")
            visualizer.generate_summary_report(
                output_path=report_path,
                core_method=results.get("core_method", "pagerank")
            )
            
            rec_path = os.path.join(temp_dir, "recommendations.csv")
            results["recommendation_table"].to_csv(rec_path, index=False, encoding='utf-8-sig')
            
            self.assertTrue(os.path.exists(data_path))
            
            network_file_exists = os.path.exists(network_path) or os.path.exists(network_path_html)
            self.assertTrue(network_file_exists, "PNG或HTML网络图文件应该存在")
            
            self.assertTrue(os.path.exists(report_path))
            self.assertTrue(os.path.exists(rec_path))
            
            self.assertGreater(os.path.getsize(data_path), 0)
            
            if os.path.exists(network_path):
                self.assertGreater(os.path.getsize(network_path), 0)
            elif os.path.exists(network_path_html):
                self.assertGreater(os.path.getsize(network_path_html), 0)
            
            self.assertGreater(os.path.getsize(report_path), 0)
            self.assertGreater(os.path.getsize(rec_path), 0)
    
    def test_strong_associations_detection(self):
        generator = SalesDataGenerator(seed=42)
        df = generator.generate_receipts(num_receipts=500)
        
        analyzer = AssociationAnalyzer()
        analyzer.load_data(df)
        analyzer.calculate_support()
        analyzer.calculate_lift()
        
        high_value_pairs = analyzer.identify_high_value_pairs(top_n=60, min_lift=1.0)
        pair_set = set()
        for p1, p2, _ in high_value_pairs:
            pair_set.add(frozenset([p1, p2]))
        
        detected_strong_pairs = 0
        total_strong_pairs = 0
        
        for association, _ in generator.strong_associations:
            for i in range(len(association)):
                for j in range(i + 1, len(association)):
                    total_strong_pairs += 1
                    pair = frozenset([association[i], association[j]])
                    if pair in pair_set:
                        detected_strong_pairs += 1
        
        if total_strong_pairs > 0:
            detection_rate = detected_strong_pairs / total_strong_pairs
            print(f"\n强关联商品对检测率: {detection_rate:.2%} ({detected_strong_pairs}/{total_strong_pairs})")
            
            self.assertGreater(detection_rate, 0.4,
                              msg=f"强关联商品对检测率 {detection_rate:.2%} 过低，期望至少 40%")
    
    def test_different_core_methods(self):
        generator = SalesDataGenerator(seed=42)
        df = generator.generate_receipts(num_receipts=500)
        
        analyzer = AssociationAnalyzer()
        
        results_pagerank = analyzer.run_analysis(df, core_method='pagerank')
        results_weighted = analyzer.run_analysis(df, core_method='weighted')
        results_count = analyzer.run_analysis(df, core_method='count')
        
        self.assertEqual(len(results_pagerank["core_products"]), 5)
        self.assertEqual(len(results_weighted["core_products"]), 5)
        self.assertEqual(len(results_count["core_products"]), 5)
        
        print("\n不同方法的Top 1核心商品:")
        print(f"  PageRank: {results_pagerank['core_products'][0][0]}")
        print(f"  加权总强度: {results_weighted['core_products'][0][0]}")
        print(f"  关联数量: {results_count['core_products'][0][0]}")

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
    print("商品关联分析工具测试套件（升级版）")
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
