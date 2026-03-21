import pandas as pd

dr_pulkit_path = r"c:\Users\richa\OneDrive\Desktop\Research paper\DR.PULKIT.xlsx"
cardio_path = r"c:\Users\richa\OneDrive\Desktop\Research paper\Cardivascular Data (Responses) .xlsx"

with open("columns.txt", "w") as f:
    f.write("--- DR.PULKIT.xlsx ---\n")
    try:
        df1 = pd.read_excel(dr_pulkit_path)
        f.write("Columns: " + str(df1.columns.tolist()) + "\n")
    except Exception as e:
        f.write("Error: " + str(e) + "\n")

    f.write("\n--- Cardivascular Data (Responses) .xlsx ---\n")
    try:
        df2 = pd.read_excel(cardio_path)
        f.write("Columns: " + str(df2.columns.tolist()) + "\n")
    except Exception as e:
        f.write("Error: " + str(e) + "\n")
