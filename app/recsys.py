import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Тестовые данные: пользователи и их оценки товаров
data = {
    "user":    [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
    "product": ["laptop", "phone", "tablet", "laptop", "headphones", "phone", "tablet", "headphones", "laptop", "tablet"],
    "rating":  [5, 3, 4, 4, 5, 2, 5, 3, 3, 4]
}

df = pd.DataFrame(data)

# Матрица пользователь-товар
user_item_matrix = df.pivot_table(index="user", columns="product", values="rating", fill_value=0)

# Косинусное сходство между пользователями
similarity_matrix = cosine_similarity(user_item_matrix)
similarity_df = pd.DataFrame(similarity_matrix, index=user_item_matrix.index, columns=user_item_matrix.index)

def get_recommendations(user_id: int, top_n: int = 3):
    if user_id not in similarity_df.index:
        return {"error": f"Пользователь {user_id} не найден"}

    # Находим похожих пользователей
    similar_users = similarity_df[user_id].drop(user_id).sort_values(ascending=False)
    most_similar_user = similar_users.idxmax()

    # Товары похожего пользователя которые текущий не смотрел
    current_user_products = set(df[df["user"] == user_id]["product"])
    similar_user_products = df[df["user"] == most_similar_user].sort_values("rating", ascending=False)

    recommendations = similar_user_products[
        ~similar_user_products["product"].isin(current_user_products)
    ]["product"].tolist()[:top_n]

    return {
        "user_id": user_id,
        "recommendations": recommendations,
        "based_on_user": int(most_similar_user)
    }