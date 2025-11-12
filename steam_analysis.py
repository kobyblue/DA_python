import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import re

plt.style.use('ggplot')

def load_and_clean_data(filepath='steam.csv'):
    """
    Tải và làm sạch dữ liệu từ file CSV (Bước 1 & 2).
    """
    print("Bắt đầu tải và làm sạch dữ liệu...")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file '{filepath}'.")
        print("Vui lòng tải dataset từ Kaggle (Steam Store Games (Clean dataset)) và đổi tên thành 'steam.csv'.")
        return None

    df.dropna(subset=['name', 'genres', 'steamspy_tags'], inplace=True)

    df.drop_duplicates(subset=['appid', 'name'], inplace=True)


    df['release_date'] = pd.to_datetime(df['release_date'])
    df['release_year'] = df['release_date'].dt.year

    df['total_ratings'] = df['positive_ratings'] + df['negative_ratings']

    df['positive_rate'] = df.apply(
        lambda row: row['positive_ratings'] / row['total_ratings'] if row['total_ratings'] > 0 else 0,
        axis=1
    )

    print(f"Làm sạch hoàn tất. Tổng số game hợp lệ: {len(df)}")
    return df

def perform_eda(df):
    """
    Thực hiện Khai phá Dữ liệu (EDA) và lưu biểu đồ (Bước 3).
    """
    print("Bắt đầu thực hiện EDA...")


    try:

        genres_expanded = df['genres'].str.split(';', expand=False).explode()

        genres_df = genres_expanded.reset_index(drop=True).to_frame(name='genre')

        top_15_genres = genres_df['genre'].value_counts().index[:15]

        plt.figure(figsize=(12, 8))
        

        sns.countplot(
            data=genres_df,
            y='genre',
            order=top_15_genres,
            palette='viridis',
            hue='genre',  
            legend=False  
        )

        plt.title('Top 15 Most Popular Game Genres')
        plt.xlabel('Number of Games')
        plt.ylabel('Genre')
        plt.tight_layout()
        plt.savefig('genre_popularity.png')
        print("Đã lưu biểu đồ 'genre_popularity.png'")
    except Exception as e:
        print(f"Lỗi khi vẽ biểu đồ thể loại: {e}")

    try:
        plt.figure(figsize=(12, 6))

        current_year = pd.Timestamp.now().year
        year_data = df[(df['release_year'] > 1995) & (df['release_year'] <= current_year)]

        year_counts = year_data['release_year'].value_counts().sort_index()
        sns.lineplot(x=year_counts.index, y=year_counts.values)

        plt.title('Game Release Trend Over Years')
        plt.xlabel('Release Year')
        plt.ylabel('Number of Games')
        plt.xlim(1996, current_year) 
        plt.savefig('release_trend.png')
        print("Đã lưu biểu đồ 'release_trend.png'")
    except Exception as e:
        print(f"Lỗi khi vẽ biểu đồ xu hướng: {e}")


    try:
        
        df_rated = df[df['total_ratings'] > 100].copy()
        
        df_rated = df_rated[df_rated['price'] < 100]

        plt.figure(figsize=(12, 7))
        sns.scatterplot(data=df_rated, x='price', y='positive_rate', alpha=0.5, s=10)

        plt.title('Price vs. Positive Rating (Games > 100 reviews)')
        plt.xlabel('Price (USD)')
        plt.ylabel('Positive Rating Rate')
        plt.ylim(0, 1) 
        plt.savefig('price_vs_rating.png')
        print("Đã lưu biểu đồ 'price_vs_rating.png'")
    except Exception as e:
        print(f"Lỗi khi vẽ biểu đồ giá vs rating: {e}")

    print("EDA hoàn tất.")

def build_recommendation_system(df):
    """
    Xây dựng hệ thống gợi ý (Content-based) và lưu mô hình (Bước 4).
    """
    print("Bắt đầu xây dựng mô hình gợi ý...")
    

    df['features'] = df['genres'].fillna('') + ' ' + df['steamspy_tags'].fillna('')

    df['features'] = df['features'].apply(lambda x: re.sub(r'[^a-zA-Z\s]', '', x).lower())

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['features'])


    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


    try:
        joblib.dump(cosine_sim, 'cosine_sim_matrix.pkl')

        df.to_csv('cleaned_steam_data.csv', index=False)
        print("Đã lưu mô hình 'cosine_sim_matrix.pkl' và dữ liệu 'cleaned_steam_data.csv'.")
    except Exception as e:
        print(f"Lỗi khi lưu mô hình: {e}")

    return cosine_sim, df

def test_recommendations(df, cosine_sim, game_name="Counter-Strike: Global Offensive"):
    """
    Hàm test thử mô hình gợi ý.
    """
    print(f"\n--- Thử nghiệm gợi ý cho game: '{game_name}' ---")
    

    indices = pd.Series(df.index, index=df['name']).drop_duplicates()

    try:

        idx = indices[game_name]

        sim_scores = list(enumerate(cosine_sim[idx]))

        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        sim_scores = sim_scores[1:11]

        game_indices = [i[0] for i in sim_scores]

        print(df['name'].iloc[game_indices])
    except KeyError:
        print(f"Không tìm thấy game có tên '{game_name}' trong dữ liệu.")
    except Exception as e:
        print(f"Lỗi khi tìm gợi ý: {e}")

def main():
    df = load_and_clean_data(filepath='steam.csv')
    if df is not None:
        perform_eda(df)
        cosine_sim, df_cleaned = build_recommendation_system(df)

        test_recommendations(df_cleaned, cosine_sim, game_name="Grand Theft Auto V")
        test_recommendations(df_cleaned, cosine_sim, game_name="Stardew Valley")

if __name__ == "__main__":
    main()