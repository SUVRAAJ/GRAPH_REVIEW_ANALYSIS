# Graph-Based Analysis of Online Reviews

A graph-theoretic framework to analyze relationships between reviewers and products using the Amazon Fine Food Reviews dataset. This project leverages network analysis and sentiment modeling to detect suspicious or incentivized review behavior.

---

## 🚀 Overview

This project models the review ecosystem as a **bipartite graph**, where:
- One set of nodes represents **reviewers**
- The other set represents **products**
- Edges represent **reviews**, weighted by rating scores

Unlike traditional text-only approaches, this system uses **graph structure + sentiment analysis** to uncover hidden patterns and coordinated manipulation in review data.

---

## 🛠️ Methodology

The project is divided into three main phases:

### Phase 1: Graph Construction
- Load and preprocess the dataset
- Build a **weighted bipartite graph** using NetworkX
- Nodes → Reviewers & Products  
- Edges → Review relationships (weighted by rating)

---

### Phase 2: Core Graph Algorithms
Apply network analysis techniques to extract structural insights:

- **Degree Centrality** → Identifies highly active reviewers/products  
- **PageRank** → Measures influence within the network  
- **Betweenness Centrality** → Detects bridge nodes connecting clusters  
- **Community Detection (Louvain Algorithm)** → Finds clusters of related users/products  

---

### Phase 3: Sentiment & Detection
- Apply **VADER sentiment analysis** to review text
- Map sentiment scores onto graph edges
- Identify suspicious behavior using a **3-criterion detection filter**, such as:
  - Consistently high (perfect) ratings
  - Low sentiment variation
  - Repetitive reviewing patterns across multiple products

---

## 📊 Key Results

| Metric                  | Value                         | Interpretation                         |
|------------------------|------------------------------|----------------------------------------|
| Total Nodes            | 1,066 (183 products + 883 reviewers) | Network size                           |
| Total Edges            | 883                          | Each edge represents a review          |
| Avg Shortest Path      | 3.12                         | Indicates small-world network behavior |
| Suspicious Reviewers   | 6 flagged                    | Likely incentivized or fake behavior   |

---

## 💾 Dataset Instructions

The dataset (~300 MB) is not included in this repository to maintain performance.

### Steps to set up:

1. Download the **Amazon Fine Food Reviews dataset** from Kaggle 
*kaggle.com/datasets/snap/amazon-fine-food-reviews* 
2. Extract the `Reviews.csv` file  
3. Create a folder named `data/` in the project root  
4. Place the `.csv` file inside the `data/` directory  

---

## ⚙️ Tech Stack

- Python
- NetworkX
- Pandas
- Matplotlib
- VADER Sentiment Analysis

---

## 🔍 Key Features

- Graph-based modeling of review systems  
- Multi-metric centrality analysis  
- Community detection using Louvain algorithm  
- Sentiment-integrated anomaly detection  
- Modular and scalable code structure  

---

## 🚧 Future Improvements

- Add real-time review streaming analysis  
- Integrate machine learning classification models  
- Improve visualization with interactive dashboards  
- Expand detection criteria using temporal patterns  

---

## 📌 Conclusion

This project demonstrates how combining **graph theory with sentiment analysis** can uncover deeper insights into online review ecosystems. By analyzing structural patterns instead of relying solely on text, it provides a more robust approach to detecting fake or incentivized reviews.

---

## 👨‍💻 Author

SUVRAAJ NANDWANI
