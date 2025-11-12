import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import numpy as np 

@st.cache_data()
def load_data():
    try:
        df = pd.read_csv('cleaned_steam_data.csv')
        df.dropna(subset=['name'], inplace=True)
        
        try:
            df['owners_min'] = df['owners'].apply(lambda x: int(str(x).split('-')[0].replace(',', '')))
        except ValueError as e:
            st.warning(f"Lỗi khi xử lý cột 'owners': {e}. Một số giá trị 'owners' có thể không hợp lệ.")
            df['owners_min'] = df['owners'].apply(lambda x: int(str(x).split('-')[0].replace(',', '')) if str(x).split('-')[0].replace(',', '').isdigit() else 0)

        df['owners_scaled'] = np.log1p(df['owners_min'])
        if df['owners_scaled'].max() > 0:
             df['owners_scaled'] = df['owners_scaled'].max() / df['owners_scaled'].max()
        else:
             df['owners_scaled'] = 0 
        
        return df
    except FileNotFoundError:
        return None

@st.cache_resource()
def load_model():
    try:
        cosine_sim = joblib.load('cosine_sim_matrix.pkl')
        return cosine_sim
    except FileNotFoundError:
        return None


def get_recommendations(game_name, df, cosine_sim, indices):
    w_similarity = 0.6  
    w_rating = 0.25     
    w_popularity = 0.15 
    
    try:

        idx = indices[game_name]

        sim_scores = list(enumerate(cosine_sim[idx]))

        combined_scores = []
        for i, cosine_score in sim_scores:

            row = df.iloc[i]
            rating_score = row['positive_rate']
            popularity_score = row['owners_scaled']

            combined_score = (w_similarity * cosine_score) + \
                             (w_rating * rating_score) + \
                             (w_popularity * popularity_score)
            
            combined_scores.append((i, combined_score))

        combined_scores = sorted(combined_scores, key=lambda x: x[1], reverse=True)

        combined_scores = combined_scores[1:11]
        game_indices = [i[0] for i in combined_scores]

        return df.iloc[game_indices][['name', 'genres', 'price', 'positive_rate', 'owners']]
    except KeyError:
        return f"Không tìm thấy game '{game_name}'."
    except Exception as e:
        return f"Lỗi: {e}"


st.set_page_config(page_title="Hệ Thống Gợi Ý Game Steam", layout="wide")
st.title("🚀 Hệ Thống Gợi Ý Game Steam (2020)")

df = load_data()
cosine_sim = load_model()

if df is None or cosine_sim is None:
    st.error("Lỗi: Không thể tải dữ liệu hoặc mô hình. Vui lòng chạy script `steam_analysis.py` trước.")
else:

    indices = pd.Series(df.index, index=df['name']).drop_duplicates()
  
    tab1, tab2 = st.tabs(["💡 Hệ Thống Gợi Ý", "📊 Phân Tích Dữ Liệu (EDA)"])

    with tab1:
        st.header("Tìm Game Tương Tự")
        

        game_list = df['name'].unique()
        selected_game = st.selectbox(
            "Chọn một game bạn thích:",
            options=game_list,
            index=list(game_list).index("Grand Theft Auto V") 
        )

        if st.button("Tìm Gợi Ý"):
            with st.spinner(f"Đang tìm các game tương tự như '{selected_game}'..."):
                recommendations = get_recommendations(selected_game, df, cosine_sim, indices)
                
                if isinstance(recommendations, pd.DataFrame):
                    st.subheader("Top 10 game tương tự được gợi ý (đã tối ưu):")
                    st.dataframe(
                        recommendations,
                        column_config={
                            "name": "Tên Game",
                            "genres": "Thể Loại",
                            "price": "Giá (USD)",
                            "positive_rate": st.column_config.ProgressColumn(
                                "Tỷ Lệ Tích Cực",
                                format="%.2f%%",
                                min_value=0,
                                max_value=1,
                            ),
                            "owners": "Lượng người chơi (ước tính)" 
                        },
                        use_container_width=True
                    )
                else:
                    st.warning(recommendations)

    with tab2:
        st.header("Trực Quan Hóa Dữ Liệu (EDA)")
        st.write("Các biểu đồ này được tạo tự động bởi `steam_analysis.py`.")

        try:
            st.subheader("Top 15 Thể Loại Game Phổ Biến")
            st.image('genre_popularity.png', use_column_width=True)
            
            st.subheader("Xu Hướng Phát Hành Game")
            st.image('release_trend.png', use_column_width=True)
            
            st.subheader("Mối Quan Hệ Giữa Giá và Đánh Giá")
            st.image('price_vs_rating.png', use_column_width=True)

        except FileNotFoundError:
            st.warning("Không tìm thấy file biểu đồ. Vui lòng chạy `steam_analysis.py` để tạo.")