#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import os
from typing import Optional

from data_generator import SalesDataGenerator
from association_analysis import AssociationAnalyzer
from network_visualization import NetworkVisualizer

def run_analysis(num_receipts: int = 2000, 
                 seed: int = 42,
                 output_dir: str = ".",
                 save: bool = False,
                 interactive: bool = True,
                 core_method: str = 'pagerank',
                 min_lift_display: float = 1.2,
                 top_edges: int = 60):
    print("=" * 80)
    print("商品关联分析工具（升级版）")
    print("=" * 80)
    print(f"\n参数设置：")
    print(f"  - 小票数量：{num_receipts}")
    print(f"  - 随机种子：{seed}")
    print(f"  - 输出目录：{output_dir}")
    print(f"  - 核心商品识别方法：{core_method}")
    print(f"  - 网络图最小提升度：{min_lift_display}")
    print(f"  - 网络图最大边数：{top_edges}")
    print(f"  - 交互模式：{'开启' if interactive else '关闭'}")
    print(f"  - 保存静态文件：{'是' if save else '否'}")
    print()
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("第1步：生成销售数据...")
    print("-" * 40)
    generator = SalesDataGenerator(seed=seed)
    df = generator.generate_receipts(num_receipts=num_receipts)
    
    unique_products = df["商品名称"].unique()
    print(f"  ✓ 共生成 {df['小票ID'].nunique()} 张小票，{len(df)} 条商品记录")
    print(f"  ✓ 涉及 {len(unique_products)} 种商品")
    
    if save:
        data_path = os.path.join(output_dir, "sales_data.csv")
        df.to_csv(data_path, index=False, encoding='utf-8-sig')
        print(f"  ✓ 销售数据已保存到：{data_path}")
    
    print("\n  预设强关联商品组合：")
    for i, (products, prob) in enumerate(generator.strong_associations, 1):
        print(f"    组合{i}: {', '.join(products)} (基础关联概率: {prob*100}%, 实际范围: {(prob-0.1)*100:.0f}%-{(prob+0.1)*100:.0f}%)")
    
    print("\n第2步：计算关联强度（使用提升度Lift）...")
    print("-" * 40)
    analyzer = AssociationAnalyzer()
    
    if core_method == 'pagerank':
        method_desc = "PageRank算法（忽略零权重边）"
    elif core_method == 'weighted':
        method_desc = "加权总强度"
    else:
        method_desc = "关联数量计数"
    
    print(f"  核心商品识别方法：{method_desc}")
    
    results = analyzer.run_analysis(df, core_method=core_method)
    print("  ✓ 关联强度计算完成")
    print(f"  ✓ 共分析 {len(results['products'])} 种商品")
    
    print("\n第3步：识别核心引流商品...")
    print("-" * 40)
    
    if core_method == 'pagerank':
        print("\n  核心引流商品（基于PageRank算法）：")
        for i, (product, score, _) in enumerate(results["core_products"], 1):
            print(f"    {i}. {product}")
            print(f"       • PageRank得分：{score:.6f}")
    elif core_method == 'weighted':
        print("\n  核心引流商品（基于加权总强度）：")
        for i, (product, count, strength) in enumerate(results["core_products"], 1):
            print(f"    {i}. {product}")
            print(f"       • 关联商品数量：{count}")
            print(f"       • 加权总强度：{strength:.4f}")
    else:
        print("\n  核心引流商品（基于关联数量）：")
        for i, (product, count, strength) in enumerate(results["core_products"], 1):
            print(f"    {i}. {product}")
            print(f"       • 关联商品数量：{count}")
            print(f"       • 总关联强度：{strength:.4f}")
    
    print("\n第4步：识别高价值捆绑组合（基于提升度Lift）...")
    print("-" * 40)
    print("\n  高价值捆绑组合：")
    for i, (product1, product2, lift) in enumerate(results["high_value_pairs"], 1):
        print(f"    {i}. {product1} & {product2}")
        print(f"       • 提升度(Lift)：{lift:.4f}")
        
        if lift > 3:
            strength_desc = "极强关联"
            strategy = f"【强烈推荐】将{product1}与{product2}进行捆绑销售，设置组合优惠价"
        elif lift > 2:
            strength_desc = "强关联"
            strategy = f"【推荐】将{product1}与{product2}临近陈列，考虑推出组合套餐"
        elif lift > 1.5:
            strength_desc = "中等关联"
            strategy = f"【建议】在{product1}附近适度展示{product2}，观察销售趋势"
        else:
            strength_desc = "弱关联"
            strategy = f"观察{product1}与{product2}的关联销售趋势"
        
        print(f"       • 关联强度：{strength_desc}")
        print(f"       • 推荐策略：{strategy}")
    
    print("\n第5步：生成商品关联网络图...")
    print("-" * 40)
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
    
    network_path_html = os.path.join(output_dir, "product_network.html")
    network_path_png = os.path.join(output_dir, "product_network.png")
    
    if interactive:
        print("  正在启动交互式网络图...")
        print("  操作提示：")
        print("  • 鼠标悬停在节点或边上可查看详情")
        print("  • 可拖拽平移、滚轮缩放")
        print("  • 关闭浏览器标签后继续执行...")
        fig = visualizer.generate_interactive_plot(
            title=f"商品关联网络图（{num_receipts}张小票数据分析）",
            save_path=network_path_html if save else None,
            min_lift_for_display=min_lift_display,
            top_edges=top_edges,
            auto_open=True
        )
        if save:
            try:
                fig.write_image(network_path_png, width=1600, height=1200, scale=2)
                print(f"  ✓ 静态网络图已保存到：{network_path_png}")
            except Exception as e:
                print(f"  警告: 无法保存PNG图片（需要安装kaleido）: {e}")
    else:
        fig = visualizer.generate_network_plot(
            title=f"商品关联网络图（{num_receipts}张小票数据分析）",
            save_path=network_path_html if save else None,
            show_plot=False,
            min_lift_for_display=min_lift_display,
            top_edges=top_edges
        )
        if save:
            print(f"  ✓ 网络图已保存到：{network_path_html}")
    
    print("\n第6步：生成分析报告...")
    print("-" * 40)
    report_path = os.path.join(output_dir, "analysis_report.txt")
    report = visualizer.generate_summary_report(
        output_path=report_path if save else None,
        core_method=results.get("core_method", "pagerank")
    )
    if save:
        print(f"  ✓ 分析报告已保存到：{report_path}")
    
    print("\n第7步：生成关联组合推荐表...")
    print("-" * 40)
    recommendation_path = os.path.join(output_dir, "recommendations.csv")
    if save:
        results["recommendation_table"].to_csv(recommendation_path, index=False, encoding='utf-8-sig')
        print(f"  ✓ 推荐表已保存到：{recommendation_path}")
    else:
        print(f"  推荐表预览（Top 5）：")
        print(results["recommendation_table"].head().to_string(index=False))
    
    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)
    
    if save:
        print("\n输出文件清单：")
        if save:
            print(f"  1. 销售数据：{data_path}")
        print(f"  2. 商品关联网络图：{network_path_html}")
        if save:
            print(f"  3. 分析报告：{report_path}")
            print(f"  4. 关联组合推荐表：{recommendation_path}")
    
    print("\n主要发现：")
    if results["core_products"]:
        top_product = results["core_products"][0]
        if core_method == 'pagerank':
            print(f"  • 最核心引流商品：{top_product[0]}（PageRank得分: {top_product[1]:.6f}）")
        else:
            print(f"  • 最核心引流商品：{top_product[0]}（关联了{top_product[1]}个商品）")
    
    if results["high_value_pairs"]:
        top_pair = results["high_value_pairs"][0]
        print(f"  • 最强关联商品对：{top_pair[0]} & {top_pair[1]}（提升度: {top_pair[2]:.4f}）")
    
    print("\n建议行动：")
    print("  1. 将核心引流商品作为促销活动的核心产品")
    print("  2. 对高提升度的商品对按分级策略执行")
    print("  3. 参考推荐表和分析报告制定具体的营销策略")
    print("  4. 使用 --save 参数保存所有输出文件")
    
    return results

def main():
    parser = argparse.ArgumentParser(
        description='商品关联分析工具 - 升级版',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法：
  python main.py                                      # 默认开启交互式网络图（浏览器打开）
  python main.py --save                               # 保存所有输出文件（CSV/HTML/报告）
  python main.py --num_receipts 3000                 # 生成3000张小票
  python main.py --core_method weighted               # 使用加权总强度识别核心商品
  python main.py --min_lift_display 1.5               # 只显示提升度>1.5的关联
  python main.py --top_edges 100                      # 最多显示100条边
  python main.py --no-interactive                     # 关闭交互式（仅运行分析）

功能说明：
  • 关联强度：使用标准提升度(Lift)计算
    - Lift > 3: 极强关联
    - Lift > 2: 强关联
    - Lift > 1.5: 中等关联
    - Lift > 1: 正相关
  
  • 核心商品识别方法：
    - pagerank: PageRank算法（推荐，忽略零权重边）
    - weighted: 加权总强度（所有关联提升度之和）
    - count: 关联数量计数（仅考虑数量）
  
  • 网络图（Plotly交互式）：
    - 可拖拽平移、滚轮缩放
    - 鼠标悬停显示详情（提升度、关联商品等）
    - 支持保存为HTML和PNG
        '''
    )
    
    parser.add_argument('--num_receipts', type=int, default=2000,
                        help='生成的小票数量（默认：2000）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，用于复现结果（默认：42）')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='输出文件目录（默认：当前目录）')
    parser.add_argument('--save', action='store_true',
                        help='保存所有输出文件（销售数据CSV、网络图HTML/PNG、分析报告、推荐表）')
    parser.add_argument('--no-interactive', dest='interactive', action='store_false',
                        help='关闭交互式网络图（仅运行分析，不打开浏览器）')
    parser.add_argument('--core_method', type=str, default='pagerank',
                        choices=['pagerank', 'weighted', 'count'],
                        help='核心商品识别方法（默认：pagerank）')
    parser.add_argument('--min_lift_display', type=float, default=1.2,
                        help='网络图显示的最小提升度（默认：1.2）')
    parser.add_argument('--top_edges', type=int, default=60,
                        help='网络图最多显示的边数（默认：60）')
    
    args = parser.parse_args()
    
    try:
        results = run_analysis(
            num_receipts=args.num_receipts,
            seed=args.seed,
            output_dir=args.output_dir,
            save=args.save,
            interactive=args.interactive,
            core_method=args.core_method,
            min_lift_display=args.min_lift_display,
            top_edges=args.top_edges
        )
        return 0
    except Exception as e:
        print(f"\n错误：{e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
