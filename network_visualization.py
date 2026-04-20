import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple, Optional
import numpy as np
import platform
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

class NetworkVisualizer:
    def __init__(self):
        self.graph = None
        self.core_products = []
        self.high_value_pairs = []
        self.products = []
        self.lift_matrix = None
        self.product_index = {}
        self.pos = None
        self._setup_chinese_font()
        
    def _setup_chinese_font(self):
        system = platform.system()
        
        font_candidates = []
        
        if system == 'Darwin':
            font_candidates = [
                'Hiragino Sans GB',
                'PingFang SC',
                'STHeiti',
            ]
        elif system == 'Windows':
            font_candidates = [
                'Microsoft YaHei',
                'SimHei',
            ]
        else:
            font_candidates = [
                'WenQuanYi Zen Hei',
                'Noto Sans CJK SC',
            ]
        
        font_found = False
        for font_name in font_candidates:
            try:
                font_prop = matplotlib.font_manager.FontProperties(family=font_name)
                font_file = matplotlib.font_manager.findfont(font_prop)
                if font_file and 'DejaVu' not in font_file:
                    plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                    plt.rcParams['axes.unicode_minus'] = False
                    print(f"已设置中文字体: {font_name}")
                    font_found = True
                    break
            except Exception:
                continue
        
        if not font_found:
            print("警告: 未找到中文字体，中文可能显示为方框")
        
    def initialize_graph(self, products: List[str], lift_matrix: np.ndarray, 
                          product_index: Dict[str, int],
                          min_lift_threshold: float = 1.0):
        self.products = products
        self.lift_matrix = lift_matrix
        self.product_index = product_index
        
        self.graph = nx.Graph()
        
        for product in products:
            self.graph.add_node(product)
        
        n_products = len(products)
        edges_added = 0
        for i in range(n_products):
            for j in range(i + 1, n_products):
                lift = lift_matrix[i][j]
                if lift > min_lift_threshold:
                    self.graph.add_edge(
                        products[i], 
                        products[j], 
                        weight=lift
                    )
                    edges_added += 1
        
        print(f"已创建网络图: {len(self.graph.nodes())} 个节点, {edges_added} 条边 (提升度 > {min_lift_threshold})")
        
        return self.graph
    
    def filter_graph_by_lift(self, min_lift: float = 1.5, top_n_edges: Optional[int] = None):
        if self.graph is None:
            raise ValueError("请先调用 initialize_graph 方法初始化图")
        
        edges_to_remove = []
        edges_with_lift = []
        
        for u, v, data in self.graph.edges(data=True):
            lift = data.get('weight', 0)
            if lift < min_lift:
                edges_to_remove.append((u, v))
            else:
                edges_with_lift.append((u, v, lift))
        
        if top_n_edges is not None and len(edges_with_lift) > top_n_edges:
            edges_with_lift.sort(key=lambda x: -x[2])
            edges_to_keep = set((u, v) for u, v, _ in edges_with_lift[:top_n_edges])
            
            for u, v, _ in edges_with_lift[top_n_edges:]:
                if (u, v) not in edges_to_keep and (v, u) not in edges_to_keep:
                    edges_to_remove.append((u, v))
        
        self.graph.remove_edges_from(edges_to_remove)
        
        nodes_to_remove = [node for node, degree in dict(self.graph.degree()).items() if degree == 0]
        if nodes_to_remove:
            print(f"移除孤立节点: {nodes_to_remove}")
            self.graph.remove_nodes_from(nodes_to_remove)
        
        print(f"筛选后: {len(self.graph.nodes())} 个节点, {len(self.graph.edges())} 条边")
        
        return self.graph
    
    def set_highlight_items(self, core_products: List[Tuple], 
                            high_value_pairs: List[Tuple]):
        self.core_products = core_products
        self.high_value_pairs = high_value_pairs
    
    def _get_node_color_and_size(self, node, core_product_dict):
        if node in core_product_dict:
            rank, score = core_product_dict[node]
            if rank == 1:
                return '#FF4500', 35
            elif rank == 2:
                return '#FF6347', 32
            elif rank == 3:
                return '#FF7F50', 29
            elif rank == 4:
                return '#FF9966', 26
            else:
                return '#FFB380', 23
        else:
            return '#6B8E23', 20
    
    def _get_edge_color_and_width(self, u, v, lift, high_value_pair_set, max_lift):
        if (u, v) in high_value_pair_set or (v, u) in high_value_pair_set:
            return '#DC143C', 4.0
        
        normalized_lift = lift / max_lift if max_lift > 0 else 0.5
        
        if normalized_lift > 0.7:
            return '#FF8C00', 2.5
        elif normalized_lift > 0.4:
            return '#4682B4', 1.8
        else:
            return '#87CEEB', 1.2
    
    def generate_interactive_plot(self, title: str = "商品关联网络图",
                                   save_path: Optional[str] = None,
                                   min_lift_for_display: float = 1.2,
                                   top_edges: Optional[int] = 60,
                                   auto_open: bool = True):
        if self.graph is None:
            raise ValueError("请先调用 initialize_graph 方法初始化图")
        
        if min_lift_for_display > 1.0 or top_edges is not None:
            self.filter_graph_by_lift(min_lift=min_lift_for_display, top_n_edges=top_edges)
        
        if len(self.graph.nodes()) == 0:
            print("警告: 没有符合条件的节点可显示")
            return None
        
        k_value = max(1.0, 3.0 / np.sqrt(len(self.graph.nodes())))
        self.pos = nx.spring_layout(
            self.graph, 
            k=k_value, 
            iterations=200, 
            seed=42,
            weight='weight'
        )
        
        core_product_names = [p[0] for p in self.core_products]
        core_product_dict = {p[0]: (i + 1, p[1]) for i, p in enumerate(self.core_products)}
        
        high_value_pair_set = set()
        for p1, p2, _ in self.high_value_pairs:
            high_value_pair_set.add((p1, p2))
            high_value_pair_set.add((p2, p1))
        
        max_lift = max([data.get('weight', 1) for _, _, data in self.graph.edges(data=True)]) if self.graph.edges() else 1
        
        node_x = []
        node_y = []
        node_text = []
        node_colors = []
        node_sizes = []
        node_names = []
        
        for node in self.graph.nodes():
            x, y = self.pos[node]
            node_x.append(x)
            node_y.append(y)
            node_names.append(node)
            
            color, size = self._get_node_color_and_size(node, core_product_dict)
            node_colors.append(color)
            node_sizes.append(size)
            
            neighbors = list(self.graph.neighbors(node))
            neighbor_info = ""
            for neighbor in neighbors:
                edge_data = self.graph.get_edge_data(node, neighbor)
                lift = edge_data.get('weight', 0)
                neighbor_info += f"<br>  • {neighbor} (提升度: {lift:.4f})"
            
            if node in core_product_dict:
                rank, score = core_product_dict[node]
                text = f"<b>{node}</b><br>Rank: {rank}<br>PageRank: {score:.6f}"
            else:
                text = f"<b>{node}</b>"
            
            text += f"<br><br>关联商品 ({len(neighbors)}个):{neighbor_info}"
            node_text.append(text)
        
        edge_x = []
        edge_y = []
        edge_text = []
        edge_colors = []
        edge_widths = []
        
        for u, v, data in self.graph.edges(data=True):
            x0, y0 = self.pos[u]
            x1, y1 = self.pos[v]
            
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            lift = data.get('weight', 0)
            
            color, width = self._get_edge_color_and_width(u, v, lift, high_value_pair_set, max_lift)
            edge_colors.extend([color, color, color])
            edge_widths.extend([width, width, width])
            
            edge_text.append(f"<b>{u} - {v}</b><br>提升度: {lift:.4f}")
        
        fig = go.Figure()
        
        edge_traces = []
        edge_idx = 0
        for i, (u, v, data) in enumerate(self.graph.edges(data=True)):
            lift = data.get('weight', 0)
            color, width = self._get_edge_color_and_width(u, v, lift, high_value_pair_set, max_lift)
            
            x0, y0 = self.pos[u]
            x1, y1 = self.pos[v]
            
            edge_trace = go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                line=dict(width=width, color=color),
                hoverinfo='text',
                text=f"<b>{u} - {v}</b><br>提升度: {lift:.4f}",
                mode='lines',
                showlegend=False,
                name=f"{u}-{v}"
            )
            fig.add_trace(edge_trace)
        
        for rank in range(1, 6):
            legend_shown = False
            for node in self.graph.nodes():
                if node in core_product_dict:
                    node_rank, _ = core_product_dict[node]
                    if node_rank == rank:
                        color, size = self._get_node_color_and_size(node, core_product_dict)
                        x, y = self.pos[node]
                        
                        neighbors = list(self.graph.neighbors(node))
                        neighbor_info = ""
                        for neighbor in neighbors:
                            edge_data = self.graph.get_edge_data(node, neighbor)
                            lift = edge_data.get('weight', 0)
                            neighbor_info += f"<br>  • {neighbor} (提升度: {lift:.4f})"
                        
                        _, score = core_product_dict[node]
                        text = f"<b>{node}</b><br>Rank: {rank}<br>PageRank: {score:.6f}"
                        text += f"<br><br>关联商品 ({len(neighbors)}个):{neighbor_info}"
                        
                        legend_label = f"Top {rank} 核心商品" if not legend_shown else None
                        
                        node_trace = go.Scatter(
                            x=[x],
                            y=[y],
                            mode='markers+text',
                            marker=dict(
                                showscale=False,
                                color=color,
                                size=size,
                                line=dict(width=2, color='white')
                            ),
                            text=[node],
                            textposition="top center",
                            hoverinfo='text',
                            hovertext=[text],
                            name=legend_label if legend_label else "",
                            showlegend=not legend_shown,
                            legendgroup=f"core_{rank}"
                        )
                        fig.add_trace(node_trace)
                        legend_shown = True
        
        other_nodes_shown = False
        for node in self.graph.nodes():
            if node not in core_product_dict:
                color, size = self._get_node_color_and_size(node, core_product_dict)
                x, y = self.pos[node]
                
                neighbors = list(self.graph.neighbors(node))
                neighbor_info = ""
                for neighbor in neighbors:
                    edge_data = self.graph.get_edge_data(node, neighbor)
                    lift = edge_data.get('weight', 0)
                    neighbor_info += f"<br>  • {neighbor} (提升度: {lift:.4f})"
                
                text = f"<b>{node}</b>"
                text += f"<br><br>关联商品 ({len(neighbors)}个):{neighbor_info}"
                
                legend_label = "普通商品" if not other_nodes_shown else None
                
                node_trace = go.Scatter(
                    x=[x],
                    y=[y],
                    mode='markers+text',
                    marker=dict(
                        showscale=False,
                        color=color,
                        size=size,
                        line=dict(width=1, color='white')
                    ),
                    text=[node],
                    textposition="top center",
                    hoverinfo='text',
                    hovertext=[text],
                    name=legend_label if legend_label else "",
                    showlegend=not other_nodes_shown,
                    legendgroup="other"
                )
                fig.add_trace(node_trace)
                other_nodes_shown = True
        
        annotations = []
        if self.core_products:
            core_text = "核心引流商品：<br>"
            for i, (product, score, _) in enumerate(self.core_products, 1):
                core_text += f"{i}. {product}<br>"
            
            annotations.append(dict(
                xref='paper', yref='paper',
                x=0.01, y=0.99,
                xanchor='left', yanchor='top',
                text=core_text,
                font=dict(size=12),
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='lightgray',
                borderwidth=1,
                borderpad=4,
                showarrow=False
            ))
        
        if self.high_value_pairs:
            high_text = "高价值捆绑组合 Top 3：<br>"
            for i, (p1, p2, lift) in enumerate(self.high_value_pairs[:3], 1):
                high_text += f"{i}. {p1} & {p2} (提升度: {lift:.2f})<br>"
            
            annotations.append(dict(
                xref='paper', yref='paper',
                x=0.99, y=0.99,
                xanchor='right', yanchor='top',
                text=high_text,
                font=dict(size=12),
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='lightgray',
                borderwidth=1,
                borderpad=4,
                showarrow=False
            ))
        
        legend_text = "图例说明：<br>"
        legend_text += "• <span style='color:#DC143C'>深红色边</span>: 高价值捆绑组合<br>"
        legend_text += "• <span style='color:#FF8C00'>橙色边</span>: 强关联<br>"
        legend_text += "• <span style='color:#4682B4'>蓝色边</span>: 中等关联<br>"
        legend_text += "• <span style='color:#87CEEB'>浅蓝色边</span>: 弱关联"
        
        annotations.append(dict(
            xref='paper', yref='paper',
            x=0.5, y=0.01,
            xanchor='center', yanchor='bottom',
            text=legend_text,
            font=dict(size=11),
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='lightgray',
            borderwidth=1,
            borderpad=4,
            showarrow=False
        ))
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, color='#333333'),
                x=0.5,
                y=0.95
            ),
            showlegend=True,
            hovermode='closest',
            margin=dict(l=40, r=40, t=80, b=80),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                fixedrange=False
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                fixedrange=False
            ),
            plot_bgcolor='white',
            paper_bgcolor='#f5f5f5',
            dragmode='pan',
            annotations=annotations
        )
        
        config = {
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            'modeBarButtonsToAdd': ['drawline', 'eraseshape']
        }
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path, config=config)
                print(f"网络图已保存到：{save_path}")
            else:
                try:
                    fig.write_image(save_path, width=1600, height=1200, scale=2)
                    print(f"网络图已保存到：{save_path}")
                except Exception as e:
                    html_path = save_path.replace('.png', '.html').replace('.jpg', '.html').replace('.pdf', '.html')
                    fig.write_html(html_path, config=config)
                    print(f"警告: 无法保存为静态图片（需要安装 kaleido: pip install kaleido）")
                    print(f"网络图已保存为HTML格式：{html_path}")
        
        if auto_open:
            fig.show(config=config)
        
        return fig
    
    def generate_network_plot(self, title: str = "商品关联网络图", 
                               figsize: Tuple[int, int] = (16, 12),
                               save_path: Optional[str] = None,
                               show_plot: bool = True,
                               min_lift_for_display: float = 1.2,
                               top_edges: Optional[int] = 50,
                               enable_hover: bool = True):
        return self.generate_interactive_plot(
            title=title,
            save_path=save_path,
            min_lift_for_display=min_lift_for_display,
            top_edges=top_edges,
            auto_open=show_plot
        )
    
    def generate_summary_report(self, output_path: Optional[str] = None,
                                core_method: str = 'pagerank') -> str:
        report = "=" * 80 + "\n"
        report += "商品关联分析报告\n"
        report += "=" * 80 + "\n\n"
        
        report += "一、分析方法说明\n"
        report += "-" * 40 + "\n"
        report += "• 关联强度计算：使用提升度(Lift)\n"
        report += "  - 提升度 > 1 表示正相关\n"
        report += "  - 提升度 = 1 表示独立\n"
        report += "  - 提升度 < 1 表示负相关\n"
        report += "  - 提升度 > 3：极强关联\n"
        report += "  - 提升度 > 2：强关联\n"
        report += "  - 提升度 > 1.5：中等关联\n"
        
        if core_method == 'pagerank':
            report += "• 核心商品识别：PageRank算法\n"
            report += "  - 基于商品关联网络的链接结构\n"
            report += "  - 忽略零权重边，只考虑正关联\n"
        elif core_method == 'weighted':
            report += "• 核心商品识别：加权总强度\n"
            report += "  - 所有关联提升度的总和\n"
        else:
            report += "• 核心商品识别：关联数量计数\n"
        
        report += "\n二、核心引流商品分析\n"
        report += "-" * 40 + "\n"
        report += "核心引流商品是指在关联网络中最重要的商品，这些商品通常具有较高的\n"
        report += "引流价值，可以作为促销活动的核心产品。\n\n"
        
        if self.core_products:
            for i, (product, score, _) in enumerate(self.core_products, 1):
                report += f"  {i}. {product}\n"
                if core_method == 'pagerank':
                    report += f"     • PageRank得分：{score:.6f}\n"
                elif core_method == 'weighted':
                    report += f"     • 加权总强度：{score:.4f}\n"
                else:
                    report += f"     • 关联商品数量：{score}\n"
                report += "\n"
        
        report += "三、高价值捆绑组合分析\n"
        report += "-" * 40 + "\n"
        report += "高价值捆绑组合是指提升度最高的商品对，提升度越高表示关联越强。\n"
        report += "推荐策略按提升度分为三档：\n"
        report += "  • 极强关联（Lift > 3）：强烈推荐捆绑销售、设置组合优惠\n"
        report += "  • 强关联（Lift > 2）：推荐临近陈列、考虑组合套餐\n"
        report += "  • 中等关联（Lift > 1.5）：建议适度展示、观察趋势\n\n"
        
        def get_strategy_for_report(lift, product1, product2):
            if lift > 3:
                return f"【强烈推荐】将{product1}与{product2}进行捆绑销售，设置组合优惠价"
            elif lift > 2:
                return f"【推荐】将{product1}与{product2}临近陈列，考虑推出组合套餐"
            else:
                return f"【建议】在{product1}附近适度展示{product2}，观察销售趋势"
        
        if self.high_value_pairs:
            for i, (p1, p2, lift) in enumerate(self.high_value_pairs, 1):
                report += f"  {i}. {p1} & {p2}\n"
                report += f"     • 提升度(Lift)：{lift:.4f}\n"
                
                if lift > 3:
                    strength_desc = "极强关联"
                elif lift > 2:
                    strength_desc = "强关联"
                elif lift > 1.5:
                    strength_desc = "中等关联"
                else:
                    strength_desc = "弱关联"
                
                report += f"     • 关联强度：{strength_desc}\n"
                report += f"     • 推荐策略：{get_strategy_for_report(lift, p1, p2)}\n\n"
        
        report += "四、网络图说明\n"
        report += "-" * 40 + "\n"
        report += "• 节点大小：核心引流商品节点更大\n"
        report += "• 节点颜色：\n"
        report += "  - 深红色(#FF4500)：Top 1 核心商品\n"
        report += "  - 红色系：Top 2-5 核心商品\n"
        report += "  - 绿色(#6B8E23)：普通商品\n"
        report += "• 边的粗细：提升度越高，边越粗\n"
        report += "• 边的颜色：\n"
        report += "  - 深红色(#DC143C)：高价值捆绑组合\n"
        report += "  - 橙色(#FF8C00)：强关联\n"
        report += "  - 蓝色(#4682B4)：中等关联\n"
        report += "  - 浅蓝色(#87CEEB)：弱关联\n"
        report += "• 交互功能：可拖拽平移、滚轮缩放、悬停查看详情\n\n"
        
        report += "五、建议行动\n"
        report += "-" * 40 + "\n"
        report += "1. 核心商品策略：\n"
        report += "   • 将Top核心商品作为促销活动的引流产品\n"
        report += "   • 在核心商品附近陈列其强关联商品\n"
        report += "   • 设计以核心商品为中心的套餐\n\n"
        
        report += "2. 捆绑销售策略（按提升度分级）：\n"
        report += "   • 极强关联（Lift > 3）：必须捆绑销售，设置组合优惠价\n"
        report += "   • 强关联（2 < Lift <= 3）：推荐临近陈列，考虑组合套餐\n"
        report += "   • 中等关联（1.5 < Lift <= 2）：适度展示，定期评估\n\n"
        
        report += "3. 个性化推荐：\n"
        report += "   • 根据顾客购物车中的商品推荐强关联商品\n"
        report += "   • 在收银台推荐高提升度的小商品\n\n"
        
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
    df = generator.generate_receipts(num_receipts=2000)
    
    analyzer = AssociationAnalyzer()
    results = analyzer.run_analysis(df, core_method='pagerank')
    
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
    
    print("生成交互式网络图...")
    fig = visualizer.generate_interactive_plot(
        title="商品关联网络图（2000张小票数据分析）",
        save_path="product_network.html",
        min_lift_for_display=1.2,
        top_edges=60,
        auto_open=False
    )
    
    print("\n生成分析报告...")
    report = visualizer.generate_summary_report(
        output_path="analysis_report.txt",
        core_method=results.get("core_method", "pagerank")
    )
    print(report)
