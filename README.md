# Spotify Tracks Popularity Analysis

This project performs exploratory data analysis (EDA), visualization, and popularity regression on a large-scale Spotify dataset. **Please note: The project documentation and code comments are written in Polish.**

## Project Overview

The primary goal of this project is to analyze patterns in musical attributes and attempt to predict the popularity of tracks using various machine learning models. Key tasks include:

* **Exploratory Data Analysis (EDA):** Statistical analysis of track distribution, genres, and musical features.
* **Data Visualization:** Correlation heatmaps, scatter plots, and genre-specific attribute distributions.
* **Popularity Regression:** Training models to predict a track's popularity score (0–100).

## Dataset

The project uses the **Spotify 1 Million Tracks** dataset from Kaggle.

* **Link to Dataset:** [Kaggle: Spotify 1 Million Tracks](https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks/data)
* **Scope:** Approximately 1,159,764 tracks from the years 2000–2023.
* **Variety:** Covers 82 unique musical genres and over 64,000 artists.
* **Features:** Includes 19 attributes such as `danceability`, `energy`, `loudness`, `acousticness`, `instrumentalness`, and `tempo`.

## Key Findings

* **Popularity Distribution:** The majority of tracks in the dataset have low popularity; 75% of tracks have a popularity score of 29 or lower.
* **Musical Trends:** Statistical measures show that modern tracks lean heavily toward electronic synthesis, with a median acousticness of only 0.15.
* **Predictive Challenges:** Simple linear relationships in music popularity are rare. Regression models (such as Linear Regression, Decision Trees, and SVR) revealed that while acoustic features help find similar songs, they are often insufficient on their own to predict a "hit."
