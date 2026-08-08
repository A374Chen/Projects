import numpy as np
import io
import openpyxl
from openpyxl import load_workbook 
#from scipy.stats import linregress
import pandas as pd
from scipy.stats import linregress 
import re 
import matplotlib.pyplot as plt
import os 
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.chart import ScatterChart, Reference, Series
from openpyxl.chart.trendline import Trendline
from openpyxl.chart.layout import Layout, ManualLayout
from openpyxl.chart.series import SeriesLabel

# Create a "Plate" object, so we can easily keep track of the plate name and the data associated
class Plate:
    def __init__(self, name, data):
        self.name = name
        self.data = data


# Converted the excel file to a text file to make it easier to import
# with open(r"Raw Data - Excel Sheet.txt", "rb", encoding="utf-16-le", errors="replace") as file:
#      lines = file.read()

print("List your file name below without a space in front or quotations")
i = input("here:")
df = pd.read_excel(i) #'Raw Data - Excel Sheet - Angelina.xlsx'

text_data = df.to_csv(sep="\t", index=False)


# need to "decode" to view the text properly
#text = lines.decode('utf-16')

# Split the existing batches/plates by the "~End" marker. 
batches = text_data.split('~End')

# as of now, we have split each of the plate sets, and those are in the "batches" list
# The next step is to process each, and put those in a format that we can use in Excel, while still
# preserving the plate name for each set of data

#######################################################################################################

# create an empty list to hold the new batches or plate data (each entry will be one plate)
new_batches = []

# List of plates
plates = []

# Now we want to process each of the data segments that represent each of the plates
for batch in batches:

    # split by the new line character to get each row/line that contains the data.
    lines = batch.split('\n')

    # create a new list to hold the new lines, these will be cleaned and the added here
    new_lines = []
    # keep track of the plate name for each batch/plate
    plate_name = ""

    for line in lines:

        # filter out all of the None values, and split by the tab character (this is where there were large gaps in data in the dataframe data structure)
        line = list(filter(None, line.strip('\r').split('\t')))
        # print(line) #Testing

        # get the plate name (these entries only have the plate name, no data to add here)
        if "Plate:" in line:
            plate_name = line[1]

            #TODO excel doesn't like "*" so I changed it to "star" but maybe there's something better to use?
            # The labels could be nicer too, maybe add "_" or remove spaces?
            plate_name = plate_name.replace("*", "star")
            print(plate_name)
        
        # We take the remaining lines, where there is data present and it's not one of the header lines
        # kind of a dirty way to do this, there is probably a better way
        elif ("##BLOCKS= 102" not in line) and ("Original" not in line) and ("Time" not in line) and len(line) > 1:

            # add the line to the new lines list
            new_lines.append(line)

            # print to see what lines we are keeping
            #print(line)
    
    # all of the processed lines are added to the "new batches" list
    if len(new_lines) > 0:
        new_batches.append(new_lines)

        #TODO change the column names. I think you can just loop through and label the first as "Time" and then the rest something like "Sample 1", "Sample 2", etc.
        plates.append(Plate(name= plate_name, data=pd.DataFrame(new_lines)))


# Peek at the first plate name
# print(plates[0].name)

# Peek at the first plate data
# print(plates[0].data)


#######################################################################################################
# we now have a list of Plate objects, each with a name and a dataframe of the data
# we can process each of these in excel. I started you off on adding each to the sheet, however we want to add a function
# that will do the lineplot for each of these, and also calculate and add additional info such as the slope and r^2 value for each of the samples

##Angie below Justine above (you can tell by the lack of documentation LOL) 

new_name = input("name your outputted file:")
new_name2 = new_name + ".xlsx"
filename = new_name2
plot_folder = "Plate_Plots"


if os.path.exists(filename):
    os.remove(filename)
os.makedirs(plot_folder, exist_ok=True)

# Convert time to seconds 
def convert_time_to_seconds(t):
    """Convert time-like value to seconds if not numeric."""
    try:
        if isinstance(t, (int, float)):
            return t
        if isinstance(t, str):
            parts = re.split(r'[:]', t)
            if len(parts) == 1: #SS 
                return int(parts[0]) / 60
            if len(parts) == 2:  # MM:SS
                return int(parts[0]) + float(parts[1]) / 60
            elif len(parts) == 3:  # HH:MM:SS
                return int(parts[0]) * 60 + int(parts[1]) + float(parts[2]) / 60 
        return np.nan
    except Exception:
        return np.nan


# Main export section
with pd.ExcelWriter(filename, engine="openpyxl", mode="w") as writer:
    for plate in plates:
        # safety
        if not hasattr(plate, "data") or not isinstance(plate.data, pd.DataFrame) or plate.data.empty:
            print(f"⚠️ Skipping {getattr(plate, 'name', 'Unknown')} (invalid or empty data)")
            continue

        df = plate.data.copy()
        safe_name = re.sub(r'[^A-Za-z0-9_]', '_', plate.name)[:31]


        df.iloc[:, 0] = df.iloc[:, 0].apply(convert_time_to_seconds)
        df = df.apply(pd.to_numeric, errors="coerce")
        

        temps = re.findall(r"(\d+)", plate.name)
        temps = list(map(int, temps[-2:])) if len(temps) >= 2 else [None, None]

        num_abs_cols = df.shape[1] - 2  
        half = num_abs_cols // 2

        new_headers = []
        for idx, col in enumerate(df.columns):
            if idx == 0:
                time_header = "Time (min)"
                new_headers.append(time_header)
            elif idx == 1: 
                temp_header = "Temperature"  
                new_headers.append(temp_header)
            else:
                temp_label = f"{temps[0]}°C" if (idx - 2) < half else f"{temps[1]}°C"
                new_headers.append(f"{col} ({temp_label})")


        df.columns = new_headers


        sheet = writer.book.create_sheet(title=safe_name)
        for r in dataframe_to_rows(df, index=False, header=True):
            sheet.append(r)


        x = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()  
        xvalues = Reference(sheet, min_col=1, min_row=2, max_row=len(df) + 1)


        chart = ScatterChart()
        chart.title = f"{plate.name} - Absorbance vs Time"
        chart.y_axis.title = "Absorbance (AU)\n\n"
        chart.x_axis.title = "\n\nTime (min)"
        chart.layout = Layout(manualLayout=ManualLayout(xMode="factor", x=0.5))
        chart.x_axis.title.layout = Layout(manualLayout=ManualLayout(yMode="factor", y=0.9)) 
        chart.y_axis.title.layout = Layout(manualLayout=ManualLayout(xMode="factor", x=-0.5)) 
        chart.style = 2
        chart.scatterStyle = "marker"  
        
 
        chart.x_axis.majorGridlines = None
        chart.y_axis.majorGridlines = None

       
        chart.width = 30
        chart.height = 20

        # add visible tick marks and axis labels
        chart.x_axis.majorTickMark = "out"
        chart.y_axis.majorTickMark = "out"
        chart.x_axis.tickLblPos = "nextTo"
        chart.y_axis.tickLblPos = "nextTo"
        
        
        chart.x_axis.scaling.min = 0
        chart.y_axis.scaling.min = 0   
        
     
        chart.x_axis.delete = False
        chart.y_axis.delete = False
        chart.x_axis.numFmt = "0.0"
        chart.y_axis.numFmt = "0.00"
    
        nums_abs_cols = df.shape[1] - 2
        half = nums_abs_cols // 2
        
        for j in range(2, df.shape[1]):  # skip Time & Temperature
            y = pd.to_numeric(df.iloc[0:, j], errors="coerce").to_numpy()
        

            min_len = len(y) 
            x_trim = x[:min_len]
            y_trim = y[:min_len]
            
            if np.all(np.isnan(y_trim)) or len(y_trim) == 0:
                continue

            slope, intercept, r_value, p_value, std_err = linregress(x_trim, y_trim)
            r2 = r_value**2
            
            temp_label = f"{temps[0]}°C" if (j - 2) < half else f"{temps[1]}°C"
            col_label = f"{df.columns[j]} ({temp_label})"

            yvalues = Reference(sheet, min_col=j + 1, min_row=2, max_row=len(df) + 1)
            series = Series(yvalues, xvalues, title=df.columns[j])
            series.marker.symbol = "circle"   # data points
            series.graphicalProperties.line.noFill = True  # no connecting lines
            

            trendline = Trendline(trendlineType="linear", dispEq=False, dispRSqr=False)
            series.trendline = trendline
            
            chart.legend.position = "r"  # "r", "l", "t", or "b" for right, left, top, bottom
            chart.legend.layout = Layout(
            manualLayout=ManualLayout(
            x=0,      
            y=0,
            xMode="factor",
            yMode="factor"
            )
            )
          
            equation_text = f"{col_label}: y = {slope:.4f}x + {intercept:.4f} (R²={r2:.4f})"
            series.title = SeriesLabel(v=equation_text)
            
            chart.series.append(series)

            info_row = len(df) + 5 + (j - 2) * 4
            sheet.cell(row=info_row, column=1).value = f"{df.columns[j]} slope"
            sheet.cell(row=info_row, column=2).value = slope
            sheet.cell(row=info_row + 1, column=1).value = f"{df.columns[j]} intercept"
            sheet.cell(row=info_row + 1, column=2).value = intercept
            sheet.cell(row=info_row + 2, column=1).value = f"{df.columns[j]} R²"
            sheet.cell(row=info_row + 2, column=2).value = r2

        sheet.add_chart(chart, "N2")
        print(f"Created scatter chart for plate: {safe_name}, extracted temps: {temps}")

    print("All plates processed successfully")
    
#Summary page
#Input 