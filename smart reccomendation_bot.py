import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies_df=pd.read_csv("data/movies.csv")

def recommend_content_based(user_input, top_n=3):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(movies_df['genres'])

    try:
        user_index = movies_df[movies_df['title'].str.lower() == user_input.lower()].index[0]
    except:
        return ["sorry, we don't have that movie in our database."]
    
    similarity = cosine_similarity(tfidf_matrix[user_index], tfidf_matrix)
    similar_indices = similarity[0].argsort()[::-1][1:top_n+1]
    recommendations = movies_df.iloc[similar_indices]['title'].tolist()


    def run_bot():
        print*("Welcome to smart reccomendation bot!")
        name = input("what's your name? ")
        print(f"hi{name}! Let's get you some reccomendation.")

        print("\nHere are some movies in our system:")
        print(movies_df['title'].to_string(index=False))

        user_input = input("\nTell me a movie you liked from above list: ")

        print("\n Based on your taste, you might also like this:")
        recs = recommend_content_based(user_input)
        for r in recs:
            print("->", r)
            print("\n Note: This is content-based filtering based on gerne similarity.")

            if __name__ =="__main__":
                run_bot()
    