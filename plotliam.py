import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ipywidgets import interact, widgets, Dropdown, IntSlider, VBox, HBox
from IPython.display import display, clear_output
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# تنظیمات بصری
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ===================================================
# کلاس EDA پویا
# ===================================================

class DynamicEDA:
    def __init__(self, df):
        self.df = df.copy()
        self.target = 'LAW_CAT_CD'
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # حذف ستون‌های خیلی خاص از EDA
        self.categorical_cols = [c for c in self.categorical_cols if c not in ['ARREST_KEY', 'ARREST_DATE']]
        
    def show_basic_info(self):
        """اطلاعات پایه دیتاست"""
        print("="*60)
        print("📊 اطلاعات کلی دیتاست")
        print("="*60)
        print(f"شکل دیتاست: {self.df.shape}")
        print(f"\n📋 ستون‌ها ({len(self.df.columns)} ستون):")
        print("-"*40)
        
        info_df = pd.DataFrame({
            'ستون': self.df.columns,
            'نوع داده': self.df.dtypes.values,
            'تعداد غیر null': self.df.count().values,
            'تعداد null': self.df.isnull().sum().values,
            'درصد null': (self.df.isnull().sum() / len(self.df) * 100).values,
            'تعداد یکتا': self.df.nunique().values
        })
        print(info_df.to_string(index=False))
        
        print(f"\n🎯 هدف (Target): {self.target}")
        print(f"\nتوزیع هدف:")
        print(self.df[self.target].value_counts())
        print(f"\nدرصد توزیع:")
        print(self.df[self.target].value_counts(normalize=True) * 100)
    
    def plot_target_distribution(self):
        """نمودار توزیع هدف"""
        fig = make_subplots(rows=1, cols=2, 
                            subplot_titles=('تعداد مطلق', 'درصد نسبی'),
                            specs=[[{'type':'bar'}, {'type':'pie'}]])
        
        target_counts = self.df[self.target].value_counts()
        
        # بار چارت
        fig.add_trace(go.Bar(x=target_counts.index, y=target_counts.values, 
                            marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1']), row=1, col=1)
        
        # پای چارت
        fig.add_trace(go.Pie(labels=target_counts.index, values=target_counts.values,
                            hole=0.3, marker_colors=['#FF6B6B', '#4ECDC4', '#45B7D1']), row=1, col=2)
        
        fig.update_layout(title_text="توزیع انواع جرایم (LAW_CAT_CD)", height=500, showlegend=False)
        fig.show()
    
    def numeric_analysis(self):
        """تحلیل تعاملی ستون‌های عددی"""
        @interact
        def plot_numeric(col=Dropdown(options=self.numeric_cols, description='ستون:')):
            fig = make_subplots(rows=2, cols=2,
                                subplot_titles=('هیستوگرام', 'Box Plot', 'KDE Plot', 'Q-Q Plot'),
                                vertical_spacing=0.15)
            
            data = self.df[col].dropna()
            
            # هیستوگرام
            fig.add_trace(go.Histogram(x=data, nbinsx=50, name='هیستوگرام',
                                      marker_color='#FF6B6B'), row=1, col=1)
            
            # Box plot
            fig.add_trace(go.Box(y=data, name='Box Plot', marker_color='#4ECDC4'), row=1, col=2)
            
            # KDE
            from scipy import stats
            kde_x = np.linspace(data.min(), data.max(), 200)
            kde = stats.gaussian_kde(data)
            fig.add_trace(go.Scatter(x=kde_x, y=kde(kde_x), mode='lines',
                                    name='KDE', line=dict(color='#45B7D1', width=2)), row=2, col=1)
            
            # آمار
            stats_text = f"""
            <b>آمار توصیفی:</b><br>
            میانگین: {data.mean():.2f}<br>
            میانه: {data.median():.2f}<br>
            انحراف معیار: {data.std():.2f}<br>
            چارک اول: {data.quantile(0.25):.2f}<br>
            چارک سوم: {data.quantile(0.75):.2f}<br>
            چولگی: {data.skew():.2f}<br>
            کشیدگی: {data.kurtosis():.2f}
            """
            
            fig.add_annotation(text=stats_text, xref="paper", yref="paper",
                             x=1.15, y=0.5, showarrow=False,
                             font=dict(size=10), align="left")
            
            fig.update_layout(title=f"تحلیل آماری: {col}", height=800, width=1000)
            fig.show()
            
            print(f"\n📊 10 مقدار اول: {data.head(10).tolist()}")
            print(f"🔍 مقادیر نادر (outliers): {(data < data.quantile(0.01)).sum()} عدد در 1% پایین")
            print(f"🔍 مقادیر نادر بالا: {(data > data.quantile(0.99)).sum()} عدد در 1% بالا")
    
    def categorical_analysis(self):
        """تحلیل تعاملی ستون‌های دسته‌ای"""
        @interact
        def plot_categorical(col=Dropdown(options=self.categorical_cols, description='ستون:')):
            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=('تعداد', 'درصد'),
                                specs=[[{'type':'bar'}, {'type':'pie'}]])
            
            counts = self.df[col].value_counts()
            top10 = counts.head(10) if len(counts) > 10 else counts
            
            # بار چارت
            fig.add_trace(go.Bar(x=top10.index.astype(str), y=top10.values,
                                marker_color='#FF6B6B'), row=1, col=1)
            
            # پای چارت
            fig.add_trace(go.Pie(labels=top10.index.astype(str), values=top10.values,
                                hole=0.3), row=1, col=2)
            
            fig.update_layout(title=f"توزیع {col}", height=500)
            fig.show()
            
            print(f"\n📊 تعداد دسته‌های یکتا: {len(counts)}")
            print(f"\n🔝 5 دسته اول:")
            for cat, val in counts.head(5).items():
                print(f"  • {cat}: {val} ({val/len(self.df)*100:.1f}%)")
            
            # رابطه با هدف
            if col != self.target:
                print(f"\n🎯 رابطه {col} با {self.target}:")
                crosstab = pd.crosstab(self.df[col], self.df[self.target], normalize='index') * 100
                print(crosstab.head(10).round(1))
    
    def correlation_analysis(self):
        """تحلیل همبستگی با هدف"""
        # آماده‌سازی داده‌ها
        df_corr = self.df.copy()
        
        # تبدیل متغیر هدف به عددی
        target_map = {'FELONY': 3, 'MISDEMEANOR': 2, 'VIOLATION': 1}
        df_corr['TARGET_NUM'] = df_corr[self.target].map(target_map)
        
        # محاسبه همبستگی
        numeric_df = df_corr[self.numeric_cols + ['TARGET_NUM']].select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        # همبستگی با هدف
        target_corr = corr_matrix['TARGET_NUM'].drop('TARGET_NUM').sort_values(ascending=False)
        
        # نمودار
        fig = go.Figure()
        fig.add_trace(go.Bar(x=target_corr.values, y=target_corr.index,
                            orientation='h', marker_color=np.where(target_corr.values > 0, '#4ECDC4', '#FF6B6B'),
                            text=np.round(target_corr.values, 3), textposition='outside'))
        
        fig.update_layout(title="همبستگی ویژگی‌ها با نوع جرم",
                         xaxis_title="همبستگی", yaxis_title="ویژگی‌ها",
                         height=600, width=800)
        fig.show()
        
        print("\n📊 همبستگی با هدف:")
        print(target_corr.round(3))
        
        # هیتمپ کامل
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                   center=0, square=True, linewidths=0.5)
        plt.title('ماتریس همبستگی ویژگی‌ها', fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def geo_analysis(self):
        """تحلیل مکانی جرایم"""
        if 'Latitude' in self.df.columns and 'Longitude' in self.df.columns:
            # نقشه تعاملی
            fig = px.scatter_mapbox(self.df.sample(min(5000, len(self.df))),
                                   lat='Latitude', lon='Longitude',
                                   color=self.target,
                                   size_max=10, zoom=10,
                                   title=f'نقشه توزیع جرایم (نمونه {min(5000, len(self.df))} نقطه)',
                                   mapbox_style='carto-positron',
                                   hover_data=['ARREST_PRECINCT', self.target])
            fig.show()
            
            # تحلیل تراکم در precinctها
            precinct_stats = self.df.groupby('ARREST_PRECINCT').agg({
                self.target: lambda x: (x == 'FELONY').mean(),
                'Latitude': 'count'
            }).rename(columns={self.target: 'FELONY_RATE', 'Latitude': 'TOTAL_CRIMES'})
            
            precinct_stats = precinct_stats.sort_values('TOTAL_CRIMES', ascending=False).head(10)
            
            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=('ده منطقه پرجرم', 'نرخ جرایم سنگین'))
            
            fig.add_trace(go.Bar(x=precinct_stats.index.astype(str), y=precinct_stats['TOTAL_CRIMES'],
                                name='تعداد کل', marker_color='#FF6B6B'), row=1, col=1)
            
            fig.add_trace(go.Bar(x=precinct_stats.index.astype(str), y=precinct_stats['FELONY_RATE']*100,
                                name='درصد Felony', marker_color='#4ECDC4'), row=1, col=2)
            
            fig.update_layout(title="تحلیل جرایم در مناطق مختلف", height=500, showlegend=True)
            fig.show()
            
            print("\n📊 آمار مناطق:")
            print(precinct_stats.head(10))
    
    def missing_analysis(self):
        """تحلیل داده‌های گمشده"""
        missing = self.df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        
        if len(missing) > 0:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=missing.index, y=missing.values,
                                marker_color='#FF6B6B',
                                text=missing.values, textposition='outside'))
            fig.update_layout(title="داده‌های گمشده به تفکیک ستون",
                             xaxis_title="ستون", yaxis_title="تعداد داده‌های گمشده",
                             height=500)
            fig.show()
            
            print("\n📊 درصد داده‌های گمشده:")
            print((missing / len(self.df) * 100).round(2))
        else:
            print("✅ هیچ داده گمشده‌ای در دیتاست وجود ندارد!")
    
    def run_all(self):
        """اجرای همه تحلیل‌ها"""
        self.show_basic_info()
        print("\n" + "="*60)
        self.plot_target_distribution()
        print("\n" + "="*60)
        self.correlation_analysis()
        print("\n" + "="*60)
        self.missing_analysis()
        print("\n" + "="*60)
        self.geo_analysis()
    
    def interactive_dashboard(self):
        """داشبورد تعاملی کامل"""
        print("🚀 داشبورد EDA تعاملی")
        print("="*60)
        
        # ویجت‌ها
        analysis_type = Dropdown(options=['اطلاعات پایه', 'تحلیل عددی', 'تحلیل دسته‌ای', 
                                         'همبستگی', 'تحلیل مکانی', 'داده‌های گمشده'],
                                description='نوع تحلیل:')
        
        # تابع کنترل
        def run_analysis(analysis):
            clear_output(wait=True)
            print("🚀 داشبورد EDA تعاملی")
            print("="*60)
            
            if analysis == 'اطلاعات پایه':
                self.show_basic_info()
            elif analysis == 'تحلیل عددی':
                self.numeric_analysis()
            elif analysis == 'تحلیل دسته‌ای':
                self.categorical_analysis()
            elif analysis == 'همبستگی':
                self.correlation_analysis()
            elif analysis == 'تحلیل مکانی':
                self.geo_analysis()
            elif analysis == 'داده‌های گمشده':
                self.missing_analysis()
        
        # نمایش ویجت
        interact(run_analysis, analysis=analysis_type)

# ===================================================
# اجرا
# ===================================================

# فرض کنید df شما وجود دارد


# روش 2: داشبورد تعاملی (قشنگ‌تر)
# eda.interactive_dashboard()

# روش 3: تک تک دستی
# eda.show_basic_info()
# eda.plot_target_distribution()
# eda.numeric_analysis()  # تعاملی
# eda.categorical_analysis()  # تعاملی
# eda.correlation_analysis()
# eda.geo_analysis()
# eda.missing_analysis()