#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import os
from typing import Optional

from data_generator import SalesDataGenerator
from association_analysis import AssociationAnalyzer
from network_visualization import NetworkVisualizer

def run_analysis(num_receipts: int = 500, 
                 seed: int = 42,
                 output_dir: str = ".",
                 show_plot: bool = False,
                 save_data: bool = True):
    print("=" * 80)
    print("商品关联分析工具")
    print("=" * 80)
    print(f"\n参数设置：")
    print(f"  - 小票数量：{num_receipts}")
    print(f"  - 随机种子：{seed}")
    print(f"  - 输出目录：{output_dir}")
    print()
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("第1步：生成销售数据...")
    print("-" * 40)
    generator = SalesDataGenerator(seed=seed)
    df = generator.generate_receipts(num_receipts=num_receipts)
    
    if save_data:
        data_path = os.path.join(output_dir, "sales_data.csv")
        df.to_csv(data_path, index=False, encoding='utf-8-sig')
        print(f"  ✓ 销售数据已保存到：{data_path}")
        print(f"  ✓ 共生成 {df['小票ID'].nunique()} 张小票，{len(df)} 条商品记录")
    
    print("\n  强关联商品组合设置：")
    for i, (products, prob) in enumerate(generator.strong_associations, 1):
        print(f"    组合{i}: {', '.join(products)} (关联概率: {prob*100}%)")
    
    print("\n第2步：计算商品关联强度...")
    print("-" * 40)
    analyzer = AssociationAnalyzer()
    results = analyzer.run_analysis(df)
    print("  ✓ 关联强度计算完成")
    print(f"  ✓ 共分析 {len(results['products'])} 种商品")
    
    print("\n第3步：识别核心引流商品...")
    print("-" * 40)
    print("\n  核心引流商品（与其他商品关联最多的商品）：")
    for i, (product, count, strength) in enumerate(results["core_products"], 1):
        print(f"    {i}. {product}")
        print(f"       • 关联商品数量：{count}")
        print(f"       • 总关联强度：{strength:.4f}")
    
    print("\n第4步：识别高价值捆绑组合...")
    print("-" * 40)
    print("\n  高价值捆绑组合（关联强度最高的商品对）：")
    for i, (product1, product2, strength) in enumerate(results["high_value_pairs"], 1):
        print(f"    {i}. {product1} & {product2}")
        print(f"       • 关联强度：{strength:.4f}")
        print(f"       • 推荐策略：将{product1}与{product2}捆绑销售，或在{product1}附近陈列{product2}")
    
    print("\n第5步：生成商品关联网络图...")
    print("-" * 40)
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
    
    network_path = os.path.join(output_dir, "product_network.png")
    fig = visualizer.generate_network_plot(
        title=f"商品关联网络图（{num_receipts}张小票数据分析）",
        save_path=network_path,
        show_plot=show_plot
    )
    print(f"  ✓ 网络图已保存到：{network_path}")
    
    print("\n第6步：生成分析报告...")
    print("-" * 40)
    report_path = os.path.join(output_dir, "analysis_report.txt")
    report = visualizer.generate_summary_report(output_path=report_path)
    print(f"  ✓ 分析报告已保存到：{report_path}")
    
    print("\n第7步：生成关联组合推荐表...")
    print("-" * 40)
    recommendation_path = os.path.join(output_dir, "recommendations.csv")
    results["recommendation_table"].to_csv(recommendation_path, index=False, encoding='utf-8-sig')
    print(f"  ✓ 推荐表已保存到：{recommendation_path}")
    
    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)
    print("\n输出文件清单：")
    if save_data:
        print(f"  1. 销售数据：{data_path}")
    print(f"  2. 商品关联网络图：{network_path}")
    print(f"  3. 分析报告：{report_path}")
    print(f"  4. 关联组合推荐表：{recommendation_path}")
    
    print("\n主要发现：")
    if results["core_products"]:
        top_product = results["core_products"][0]
        print(f"  • 最核心引流商品：{top_product[0]}（关联了{top_product[1]}个商品）")
    
    if results["high_value_pairs"]:
        top_pair = results["high_value_pairs"][0]
        print(f"  • 最强关联商品对：{top_pair[0]} & {top_pair[1]}（关联强度：{top_pair[2]:.4f}）")
    
    print("\n建议行动：")
    print("  1. 将核心引流商品作为促销活动的核心产品")
    print("  2. 对高价值捆绑组合进行捆绑销售或临近陈列")
    print("  3. 参考推荐表制定具体的营销策略")
    
    return results

def main():
    parser = argparse.ArgumentParser(
        description='商品关联分析工具 - 分析销售小票数据，生成商品关联网络图',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法：
  python main.py                              # 使用默认参数运行
  python main.py --num_receipts 1000         # 生成1000张小票
  python main.py --seed 123                   # 使用不同的随机种子
  python main.py --output_dir ./results       # 指定输出目录
  python main.py --show_plot                  # 显示网络图
        '''
    )
    
    parser.add_argument('--num_receipts', type=int, default=500,
                        help='生成的小票数量（默认：500）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，用于复现结果（默认：42）')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='输出文件目录（默认：当前目录）')
    parser.add_argument('--show_plot', action='store_true',
                        help='是否显示网络图（默认：不显示）')
    parser.add_argument('--no_save_data', action='store_true',
                        help='不保存销售数据CSV文件（默认：保存）')
    
    args = parser.parse_args()
    
    try:
        results = run_analysis(
            num_receipts=args.num_receipts,
            seed=args.seed,
            output_dir=args.output_dir,
            show_plot=args.show_plot,
            save_data=not args.no_save_data
        )
        return 0
    except Exception as e:
        print(f"\n错误：{e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
