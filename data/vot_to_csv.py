
from astropy.table import Table

#NOTE: this should become vot file soon
input_file = "cepheid1k.vot"

#eead the VOTable
table = Table.read(input_file, format="votable")

#convert to CSV
#NOTE: remember to change name
table.write("gaia_cepheids.csv", format="csv", overwrite=True)

print("Successfully converted to gaia_cepheids.csv")
print(f"Number of Cepheids: {len(table)}")