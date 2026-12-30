# Project Topic: An Energy-Aware Data-Center Management Agent

Course: SCSC 471 - Artificial Intelligence and Neural Networks
Group Number: 3

## Project Overview
Data centres consume vast amounts of energy, much of which is dedicated to cooling server racks. This project implements an autonomous, integrated AI agent in Python to manage a simulated data centre. The agent's goal is to maintain server temperatures within safe limits while minimizing energy consumption and preventing localized hotspots.

The system integrates several AI paradigms:
*   Search Algorithms: Breadth-First Search (BFS) and A* for workload migration planning.
*   Fuzzy Logic: A Mamdani Fuzzy Controller for smooth, dynamic cooling control.
*   Machine Learning: Custom-built Linear Regression, Perceptron, and Multi-Layer Perceptron (MLP) for predictive temperature modeling and risk classification.

## Group Members & Division of Work
This project was completed collaboratively by a two-person team. 

*   Member 1 - Benedicta Enyonam Djossou (ID No: UGR0202320113) - *Focus: Weeks 1-4 & Integration*
    *   Designed the Data Centre simulation environment and DIKW vectorisation (Week 1).
    *   Implemented the Agent PEAS loop and hard safety guardrails (Week 2).
    *   Built the BFS and A* Search algorithms for workload migration (Week 3).
    *   Developed the Mamdani Fuzzy Logic Controller for dynamic cooling (Week 4).
    *   Integrated all components into the final autonomous agent loop.
      
*   Member 2 - Bismark Kyei (ID No: UGR0202320128) - *Focus: Weeks 5-7 & ML Pipeline*
    *   Generated telemetry data from the simulation environment.
    *   Built the leak-free preprocessing pipeline (Scaling and Train/Test splitting).
    *   Implemented Linear Regression from scratch using gradient descent (Week 5).
    *   Implemented a Perceptron for overheating classification (Week 6).
    *   Implemented a Multi-Layer Perceptron (MLP) with backpropagation from first principles, including gradient checking (Week 7).
    *   Developed the Forward Chaining rule base for system alerts.

## 🛠️ Tools & Technologies Used
*   Language: Python 3
*   Core Libraries: NumPy, Pandas
*   Machine Learning/AI: Scikit-Learn (for pipeline/scaling), Scikit-Fuzzy (for fuzzy logic)
*   Visualization: Matplotlib
*   Environment: Jupyter Notebooks, VS Code

## 📂 Repository Structure
*   environment.py: Contains the DataCentreEnv class simulating the server racks, temperature dynamics, and vectorized NumPy operations.
*   agent.py: The main control loop integrating the search algorithms and fuzzy logic to manage the data centre.
*   search.py: Contains the Breadth-First Search (BFS) and A* Search implementations for workload migration.
*   fuzzy_control.py: The Mamdani Fuzzy Logic Controller for determining optimal fan speeds.
*   generate_data.py: Script to run the simulation and export telemetry data to a CSV file.
*   models.py: Contains the from-scratch implementations of Linear Regression, Perceptron, and MLP, along with the forward chaining logic and gradient check.
*   experiments.ipynb: Jupyter Notebook containing the execution, outputs, and visual graphs for all weeks (1-7).
*   telemetry_data.csv: The generated dataset used to train the machine learning models.
*   requirements.txt: List of Python dependencies required to run the project.

## How to Run the Project
1.  Clone the repository 

      git clone : https://github.com/YourUsername/An-Energy-Aware-Data-Center-Mangement-Agent.git
   
    cd : An-Energy-Aware-Data-Center-Management-Agent
    
2.  Set up a virtual environment (Recommended):
   
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate
    # On Mac/Linux:
    source venv/bin/activate
    
3.  Install the required packages:
   
    pip install -r requirements.txt
    
4.  Run the simulation and generate data:
   
    python generate_data.py
    
5.  Train the Machine Learning models:
   
    python models.py
    
6.  Run the final Integrated Agent (Search + Fuzzy Logic):
   
    python agent.py
    
7.  View the experiments: Open experiments.ipynb in VS Code or Jupyter Notebook to view the code outputs and graphs.
