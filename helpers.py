import webbrowser
import pandas as pd
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns



def prepare_environment():
    global DF, SORTED_DF
    pd.set_option('display.expand_frame_repr', False)
    pd.set_option('display.max_columns', None)

    path = kagglehub.dataset_download("amitanshjoshi/spotify-1million-tracks") +'/spotify_data.csv'
    DF = pd.read_csv(path, index_col=0)

    convert_ms_to_mins()

    SORTED_DF = DF.sort_values(by="popularity", ascending = False)


def convert_ms_to_mins():
    global DF
    duration_mins = (DF['duration_ms'] / 60000).rename("duration_mins")
    DF = pd.concat([DF,duration_mins], axis=1)
    DF = DF.drop(columns = ["duration_ms"])


def print_basic_info():
    print("Liczba obiektów:", DF.shape[0])
    print("Liczba atrybutów:", DF.shape[1])
    print("Liczba braków:", DF.isnull().sum().sum())
    print("Liczba gatunków:", DF.genre.unique().shape[0])
    print("Liczba artyści:", DF.artist_name.unique().shape[0])
    
    attrs = DF.columns.to_list()
    print("Atrybuty:", )
    for i, attr in enumerate(attrs, start =1):
        print(f"{i}.", attr)


def print_descriptions():
    features_numerical = ['popularity', 'danceability', 'energy', 'acousticness', 'valence', 'speechiness', 'liveness', 'instrumentalness', 'loudness', 'tempo', 'duration_mins']
    features_categorical = ['mode','key', 'time_signature', 'year']

    print("Miary rozproszenia zbioru danych")
    print(DF[features_numerical].describe().apply(lambda x: x.apply('{0:.2f}'.format)))

    print()
    for feat in features_categorical:
        print(f"Dominanta dla atrybutu {feat.upper()} = ", DF[feat].mode()[0])

    i = 1
    for genre in DF.genre.unique():
        print()
        print(f"{i}. Miary rozproszenia gatunku {genre.upper()}")
        i = i + 1
        DF_genre = DF.loc[DF.genre==genre]
        print(DF_genre[features_numerical].describe().apply(lambda x: x.apply('{0:.2f}'.format)))

        print()
        for feat in features_categorical:
            print(f"Dominanta dla atrybutu {feat.upper()} = ", DF_genre[feat].mode()[0])


def show_genre_year_info():
    counts = DF["genre"].value_counts()
    palette = sns.color_palette("viridis", len(counts))

    plt.figure(figsize=(40, 5), dpi=100)
    sns.barplot(x=counts.index, y=counts.values, palette=palette, hue=counts.index)
    plt.xticks(rotation=60)
    plt.title("Liczba utworów na gatunek", fontsize=24, pad=20, fontweight='bold')
    plt.xlabel("Genre", fontsize=14)
    plt.ylabel("Number of tracks", fontsize=14)
    sns.despine(left=True) 
    plt.show()

    print("Dominujące gatunki: ")
    for i in range(5):
        print(f"{counts.index[i]}:", counts.values[i])

    counts = DF["year"].value_counts()
    palette = sns.color_palette("magma", len(counts))
    plt.figure(figsize=(20, 2), dpi=100)
    sns.set_style("white")

    sns.barplot(x=counts.index, y=counts.values, hue=sorted(counts.index), legend=False, palette=palette)

    plt.title("Liczba utworów na rok", pad=20, fontweight='bold')
    plt.xlabel("Year")
    plt.ylabel("Number of tracks")
    sns.despine()
    plt.show()

    print()
    print("Najwięcej utworów z lat: ")
    for i in range(5):
        print(f"{counts.index[i]}:", counts.values[i])



features = ['popularity','year', 'energy', 'tempo', 'danceability', 'acousticness', 'valence', 'speechiness', 'liveness', 'instrumentalness', 'loudness', 'duration_mins', 'mode', 'key']
features_0_to_1_scale = ['danceability', 'energy', 'acousticness', 'valence', 'speechiness', 'liveness', 'instrumentalness']
features_mixed_scale = ['loudness', 'tempo', 'popularity',  'duration_mins']
features_categorical = ['mode','key', 'time_signature', 'year']


def show_correlation_info():
    corr = DF[features].corr()
    plt.figure(figsize=(12,12))
    sns.heatmap(data=corr, annot=corr)


def show_features_info_for_popularity_sets(n_tracks:int=1000):
    most_popular_songs = SORTED_DF.head(n_tracks)

    plt.figure(figsize=(30,4))
    plt.title(f"Wykresy pudełkowe parametrów muzycznych {n_tracks} najpopularniejszych utworów")
    plt.boxplot(most_popular_songs[features_0_to_1_scale].values)
    plt.xticks(range(1, len(features_0_to_1_scale) + 1), features_0_to_1_scale)

    plt.figure(figsize=(30,4))
    for i, feat in enumerate(features_mixed_scale, start=1):
        plt.subplot(1,len(features_mixed_scale),i)
        plt.boxplot(most_popular_songs[feat])
        plt.xlabel(feat)

def show_features_info():
    plt.figure(figsize=(30,4))
    plt.title("Wykresy pudełkowe parametrów muzycznych całego zbioru")
    plt.boxplot(DF[features_0_to_1_scale].values)
    plt.xticks(range(1, len(features_0_to_1_scale) + 1), features_0_to_1_scale)
    plt.show()

    plt.figure(figsize=(30,4))
    for i, feat in enumerate(features_mixed_scale, start=1):
        plt.subplot(1,len(features_mixed_scale),i)
        plt.boxplot(DF[feat])
        plt.xlabel(feat)


    plt.figure(figsize=(30,4))
    plt.title("Histogramy parametrów muzycznych całego zbioru")
    for i, feat in enumerate(features_0_to_1_scale, start=1):
        plt.subplot(1,len(features_0_to_1_scale),i)
        plt.hist(DF[feat], bins = 20, edgecolor='black')
        plt.xlabel(feat)

    plt.figure(figsize=(30,4))
    for i, feat in enumerate(features_mixed_scale, start=1):
        plt.subplot(1,len(features_mixed_scale),i)
        plt.hist(DF[feat], bins = 20, edgecolor='black' )
        plt.xlabel(feat)
        plt.ylabel('Liczba utworów')
        

    plt.figure(figsize=(30,10))
    plt.title("Wykresy słupkowe parametrów muzycznych kategorycznych całego zbioru")
    for i, feat in enumerate(features_categorical, start=1):
        plt.subplot(2,len(features_categorical)//2,i)
        plt.xlabel(feat)
        counts = DF[feat].value_counts().sort_index()
        plt.bar(counts.index.astype(str), counts.values)

    plt.tight_layout()
    plt.show()
 

def show_scatterplots(n_samples:int=1000):
    sample = DF.sample(n_samples)
    
    plt.figure(figsize=(20, 15))
    
    plt.subplot(2,2,1)
    sns.scatterplot(data=sample, x='loudness', y='energy', alpha=0.4)
    plt.title("energy & loudness (0.78)")
    
    plt.subplot(2,2,2)
    sns.scatterplot(data=sample, x='acousticness', y='energy',alpha=0.4)
    plt.title("energy & acousticness (-0.75)")
    
    plt.subplot(2,2,3)
    sns.scatterplot(data=sample, x='popularity', y='year', alpha=0.4)
    plt.title("year & popularity (0.35)")
    
    plt.subplot(2,2,4)
    sns.scatterplot(data=sample, x='valence', y='danceability',alpha=0.4)
    plt.title("danceability & valence (0.52)")

def show_features_selected_genres_info():
    picked_genres = ['acoustic', 'classical', 'chill', 'black-metal', 'pop', 'disco', 'jazz', 'opera']
    DF_picked_genres = DF[DF['genre'].isin(picked_genres)]

    for feat in features_0_to_1_scale:
        plt.figure(figsize=(20,5))
        plt.subplot(2,1,1)
        sns.boxplot(x = 'genre', y = feat, data=DF_picked_genres[features_0_to_1_scale+["genre"]])

def show_pairplot_for_selected_genres():
    picked_genres = ['pop', 'classical', 'disco']
    DF_picked_genres1 = SORTED_DF[SORTED_DF['genre']==picked_genres[0]].head(1000)
    DF_picked_genres2 = SORTED_DF[SORTED_DF['genre']==picked_genres[1]].head(1000)
    merged = pd.concat([DF_picked_genres1, DF_picked_genres2], axis=0)
    sns.pairplot(merged[features_0_to_1_scale+['genre']], kind='scatter', hue = 'genre')

def show_pairplot(nItems:int=None, genre:str=None):
    if nItems == None:
        nItems = DF.shape[0]

    if genre != None:
        d = DF[DF.genre==genre]
    else: 
        d = DF
    sns.pairplot(d[features_0_to_1_scale].head(nItems), kind='scatter')



from IPython.display import display

def show_dataset_popular_tracks_info():

    most_popular = SORTED_DF.iloc[0]
    print("Utwór o najwyższej popularności w całym zbiorze")
    display(most_popular.to_frame().transpose())

    print("Hity wg rocznika:")
    grouped_by_year = SORTED_DF.groupby("year").first()
    display(grouped_by_year)

    print("Hity wg gatunku:")
    grouped_by_genre = SORTED_DF.groupby("genre").first()
    display(grouped_by_genre)


    counts = grouped_by_year["genre"].value_counts().sort_index()
    plt.figure(figsize=(14, 3))

    plt.title("Dominacja gatunków w hitach rocznych")
    plt.bar(counts.index, counts.values)

    plt.xlabel("Genre")
    plt.ylabel("Number of tracks")
    plt.show()

    counts = grouped_by_year["time_signature"].value_counts().sort_index()
    plt.figure(figsize=(14, 3))
    plt.subplot(1,2,1)
    plt.title("Dla hitów wg rocznika")
    plt.bar(counts.index, counts.values)
    plt.xticks(range(8))
    plt.xlabel("Time signature")
    plt.ylabel("Number of tracks")


    counts = grouped_by_genre["time_signature"].value_counts().sort_index()
    plt.subplot(1,2,2)

    plt.title("Dla hitów wg gatunku")
    plt.bar(counts.index, counts.values)
    plt.xticks(range(8))
    plt.xlabel("Time signature")
    plt.ylabel("Number of tracks")

    plt.show()
    print("Liczba obiektów w których time_signature = 0:",DF[DF.time_signature == 0].shape[0])
