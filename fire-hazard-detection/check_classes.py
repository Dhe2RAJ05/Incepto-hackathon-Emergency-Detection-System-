import os
import xml.etree.ElementTree as ET

xml_dir = r"d:\Vigilo\fire-hazard-detection\Annotations\Annotations"
classes = set()

for filename in os.listdir(xml_dir):
    if filename.endswith(".xml"):
        tree = ET.parse(os.path.join(xml_dir, filename))
        root = tree.getroot()
        for obj in root.findall("object"):
            name = obj.find("name").text
            classes.add(name)

print("Classes found:", sorted(list(classes)))
