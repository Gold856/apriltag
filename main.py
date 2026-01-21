import csv

total = []
with open("raw1.txt", "r") as file:
    for x in file:
        total += [float(x.strip())]

print(sum(total))
total.sort(reverse=True)
print(total[10:])
print(sum(total[60:]))
