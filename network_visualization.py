import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple, Optional
import numpy as np

class NetworkVisualizer:
    def __init__(self):
        self.graph = None
        self.core_products = []
        self.high_value_pairs = []
        self.products = []
        self.association_matrix = None
        self.product_index = {}
        
    def initialize_graph(self, products: List[str], association_matrix: np.ndarray, 
                          product_index: Dict[str, int]):
        self.products = products
        self.association_matrix = association_matrix
        self.product_index = product_index
        
        self.graph = nx.Graph()
        
        for product in products:
            self.graph.add_node(product)
        
        n_products = len(products)
        for i in range(n_products):
            for j in range(i + 1, n_products):
                strength = association_matrix[i][j]
                if strength > 0:
                    self.graph.add_edge(
                        products[i], 
                        products[j], 
                        weight=strength
                    )
        
        return self.graph
    
    def set_highlight_items(self, core_products: List[Tuple[str, int, float]], 
                            high_value_pairs: List[Tuple[str, str, float]]):
        self.core_products = core_products
        self.high_value_pairs = high_value_pairs
        
    def generate_network_plot(self, title: str = "商品关联网络图", 
                               figsize: Tuple[int, int] = (16, 12),
                               save_path: Optional[str] = None,
                               show_plot: bool = True):
        if self.graph is None:
            raise ValueError("请先调用 initialize_graph 方法初始化图")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        pos = nx.spring_layout(self.graph, k=2, iterations=100, seed=42)
        
        core_product_names = [p[0] for p in self.core_products]
        high_value_pair_set = set()
        for p1, p2, _ in self.high_value_pairs:
            high_value_pair_set.add((p1, p2))
            high_value_pair_set.add((p2, p1))
        
        node_colors = []
        node_sizes = []
        for node in self.graph.nodes():
            if node in core_product_names:
                rank = core_product_names.index(node) + 1
                if rank == 1:
                    node_colors.append('#FF4500')
                elif rank == 2:
                    node_colors.append('#FF6347')
                elif rank == 3:
                    node_colors.append('#FF7F50')
                elif rank == 4:
                    node_colors.append('#FF9966')
                else:
                    node_colors.append('#FFB380')
                node_sizes.append(3000 - (rank - 1) * 400)
            else:
                node_colors.append('#6B8E23')
                node_sizes.append(1000)
        
        edge_colors = []
        edge_widths = []
        for u, v, data in self.graph.edges(data=True):
            if (u, v) in high_value_pair_set:
                edge_colors.append('#DC143C')
                edge_widths.append(4)
            else:
                edge_colors.append('#87CEEB')
                edge_widths.append(1.5)
        
        nx.draw_networkx_nodes(
            self.graph, pos,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.8,
            ax=ax
        )
        
        nx.draw_networkx_edges(
            self.graph, pos,
            edge_color=edge_colors,
            width=edge_widths,
            alpha=0.6,
            ax=ax
        )
        
        nx.draw_networkx_labels(
            self.graph, pos,
            font_size=10,
            font_family='SimHei',
            font_weight='bold',
            ax=ax
        )
        
        legend_elements = [
            mpatches.Patch(color='#FF4500', label='Top 1 核心引流商品'),
            mpatches.Patch(color='#FF6347', label='Top 2 核心引流商品'),
            mpatches.Patch(color='#FF7F50', label='Top 3 核心引流商品'),
            mpatches.Patch(color='#6B8E23', label='普通商品'),
            plt.Line2D([0], [0], color='#DC143C', linewidth=4, label='高价值捆绑组合'),
            plt.Line2D([0], [0], color='#87CEEB', linewidth=1.5, label='普通关联')
        ]
        
        ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
        
        info_text = "图例说明：\n"
        info_text += "• 红色系节点：核心引流商品（按关联数量排序）\n"
        info_text += "• 绿色节点：普通商品\n"
        info_text += "• 粗红边：高价值捆绑组合（关联强度最高）\n"
        info_text += "• 细蓝边：普通商品关联\n"
        
        if self.core_products:
            info_text += "\n核心引流商品：\n"
            for i, (product, count, strength) in enumerate(self.core_products, 1):
                info_text += f"  {i}. {product} (关联{count}个商品)\n"
        
        if self.high_value_pairs:
            info_text += "\n高价值捆绑组合 Top 3：\n"
            for i, (p1, p2, strength) in enumerate(self.high_value_pairs[:3], 1):
                info_text += f"  {i}. {p1} & {p2}\n"
        
        plt.figtext(0.02, 0.02, info_text, fontsize=9, 
                   verticalalignment='bottom',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f"网络图已保存到：{save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return fig
    
    def generate_summary_report(self, output_path: Optional[str] = None) -> str:
        report = "=" * 80 + "\n"
        report += "商品关联分析报告\n"
        report += "=" * 80 + "\n\n"
        
        report += "一、核心引流商品分析\n"
        report += "-" * 40 + "\n"
        report += "核心引流商品是指与其他商品关联最多的商品，这些商品通常具有较高的\n"
        report += "引流价值，可以作为促销活动的核心产品。\n\n"
        
        if self.core_products:
            for i, (product, count, strength) in enumerate(self.core_products, 1):
                report += f"  {i}. {product}\n"
                report += f"     • 关联商品数量：{count}\n"
                report += f"     • 总关联强度：{strength:.4f}\n\n"
        
        report += "二、高价值捆绑组合分析\n"
        report += "-" * 40 + "\n"
        report += "高价值捆绑组合是指关联强度最高的商品对，这些组合适合进行捆绑销售。\n\n"
        
        if self.high_value_pairs:
            for i, (p1, p2, strength) in enumerate(self.high_value_pairs, 1):
                report += f"  {i}. {p1} & {p2}\n"
                report += f"     • 关联强度：{strength:.4f}\n"
                report += f"     • 推荐策略：将{p1}与{p2}捆绑销售，或在{p1}附近陈列{p2}\n\n"
        
        report += "三、网络图说明\n"
        report += "-" * 40 + "\n"
        report += "• 节点大小：核心引流商品节点更大，按关联数量排序\n"
        report += "• 节点颜色：红色系为核心引流商品，绿色为普通商品\n"
        report += "• 边的粗细：高价值捆绑组合边更粗\n"
        report += "• 边的颜色：红色为高价值捆绑组合，蓝色为普通关联\n\n"
        
        report += "=" * 80 + "\n"
        report += "报告生成完毕\n"
        report += "=" * 80 + "\n"
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"分析报告已保存到：{output_path}")
        
        return report

if __name__ == "__main__":
    from data_generator import SalesDataGenerator
    from association_analysis import AssociationAnalyzer
    
    generator = SalesDataGenerator(seed=42)
    df = generator.generate_receipts(num_receipts=500)
    
    analyzer = AssociationAnalyzer()
    results = analyzer.run_analysis(df)
    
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
    
    print("生成网络图...")
    fig = visualizer.generate_network_plot(
        title="商品关联网络图（500张小票数据分析）",
        save_path="product_network.png",
        show_plot=False
    )
    
    print("\n生成分析报告...")
    report = visualizer.generate_summary_report(output_path="analysis_report.txt")
    print(report)
