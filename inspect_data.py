import pandas as pd

file_path = r"c:\Users\richa\OneDrive\Desktop\Research paper\Cardivascular Data (Responses) .xlsx"
try:
    df = pd.read_excel(file_path)
    
    with open(r"c:\Users\richa\OneDrive\Desktop\Research paper\cardio_risk_system\schema_output.txt", "w", encoding="utf-8") as f:
        f.write("Columns:\n")
        f.write(str(list(df.columns)) + "\n\n")
        
        f.write("Missing values:\n")
        f.write(str(df.isnull().sum()) + "\n\n")
        
        f.write("Data Types:\n")
        f.write(str(df.dtypes) + "\n\n")
        
        f.write("First row sample:\n")
        for k, v in df.iloc[-1].to_dict().items():
            f.write(f"  {k}: {v}\n")
            
        f.write("\nUnique values in small categorical columns:\n")
        for col in df.columns:
            if df[col].nunique() < 15:
                f.write(f"  {col}: {df[col].unique()}\n")
                
except Exception as e:
    with open(r"c:\Users\richa\OneDrive\Desktop\Research paper\cardio_risk_system\schema_output.txt", "w", encoding="utf-8") as f:
        f.write(f"Error: {e}")
