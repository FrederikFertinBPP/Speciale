from pathlib import Path
import subprocess

gs = Path("C:\\Program Files\\gs\\gs10.07.1\\bin\\gswin64c.exe")

eps_file = "Bright_Green_CMYK.eps"
png_file = "figure.png"

subprocess.run([
    str(gs),
    "-dSAFER",
    "-dBATCH",
    "-dNOPAUSE",
    "-sDEVICE=pngalpha",
    "-r1800",
    f"-sOutputFile={png_file}",
    str(eps_file)
], check=True)

print(f"Created: {png_file}")