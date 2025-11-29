 # resource_allocation.py
# Código para alocação de recursos usando matrizes (heurística greedy)
# Requisitos: pandas, numpy
# Para rodar: pip install pandas numpy
# Em Jupyter, basta colar e executar as células.

import numpy as np
import pandas as pd

# ---------------------------
# Dados de exemplo (edite aqui)
# ---------------------------
employees = ["F1", "F2", "F3", "F4"]
skills = ["Programming", "Management", "Design", "Testing"]
projects = ["P1", "P2", "P3"]

# M1: Employees x Skills (0-3 proficiency)
M1 = pd.DataFrame([
    [3, 1, 0, 2],   # F1
    [2, 3, 1, 1],   # F2
    [0, 2, 3, 0],   # F3
    [1, 1, 2, 3],   # F4
], index=employees, columns=skills)

# M2: Availability hours per employee (hours)
M2 = pd.Series([20, 15, 10, 25], index=employees, name="HoursAvailable")

# M3: Projects x Skills requirements (0-3)
M3 = pd.DataFrame([
    [2, 1, 0, 1],   # P1
    [0, 2, 2, 0],   # P2
    [3, 1, 1, 2],   # P3
], index=projects, columns=skills)

# M4: Hours required per project
M4 = pd.Series([40, 30, 60], index=projects, name="HoursRequired")

# ---------------------------
# 1) Compatibilidade (M5)
# ---------------------------
# Para cada employee e projeto: soma_h min(M1[e,h], M3[p,h])
compat = pd.DataFrame(index=employees, columns=projects, dtype=float)
for e in employees:
    for p in projects:
        compat.loc[e, p] = np.minimum(M1.loc[e].values, M3.loc[p].values).sum()

# Normaliza compatibilidade por projeto (0-1)
compat_norm = compat.divide(compat.max(axis=0), axis=1).fillna(0)

# ---------------------------
# 2) Alocação greedy por hora
# ---------------------------
remaining_employee_hours = M2.copy().astype(int)
remaining_project_hours = M4.copy().astype(int)

alloc = pd.DataFrame(0, index=employees, columns=projects, dtype=int)

max_iter = int((remaining_employee_hours.sum() + remaining_project_hours.sum()) * 4)
iter_count = 0

while remaining_project_hours.sum() > 0 and remaining_employee_hours.sum() > 0 and iter_count < max_iter:
    iter_count += 1
    score = compat_norm.copy()
    # Zera onde não há horas disponíveis ou não há necessidade no projeto
    for e in employees:
        if remaining_employee_hours[e] <= 0:
            score.loc[e] = 0
    for p in projects:
        if remaining_project_hours[p] <= 0:
            score[p] = 0
    if (score.values == 0).all():
        break
    max_score = score.values.max()
    candidates = np.argwhere(score.values == max_score)
    # Desempate: escolher funcionário com mais horas e projeto com maior necessidade
    best = None
    best_metric = -1
    for r, c in candidates:
        e = employees[r]
        p = projects[c]
        metric = remaining_employee_hours[e] + remaining_project_hours[p] * 0.01
        if metric > best_metric:
            best_metric = metric
            best = (e, p)
    e, p = best
    qty = min(1, int(remaining_employee_hours[e]), int(remaining_project_hours[p]))
    if qty <= 0:
        compat_norm.loc[e, p] = 0
        continue
    alloc.loc[e, p] += qty
    remaining_employee_hours[e] -= qty
    remaining_project_hours[p] -= qty

# Se restarem horas de projeto, preencha com qualquer funcionário disponível (sem compat)
if remaining_project_hours.sum() > 0 and remaining_employee_hours.sum() > 0:
    for p in projects:
        while remaining_project_hours[p] > 0 and remaining_employee_hours.sum() > 0:
            e = remaining_employee_hours.idxmax()
            if remaining_employee_hours[e] <= 0:
                break
            qty = min(int(remaining_employee_hours[e]), int(remaining_project_hours[p]))
            if qty <= 0:
                break
            alloc.loc[e, p] += qty
            remaining_employee_hours[e] -= qty
            remaining_project_hours[p] -= qty

# ---------------------------
# 3) Resultados e export
# ---------------------------
alloc_hours = alloc.copy()
alloc_hours.index.name = "Employee"
alloc_hours.columns.name = "Project"

employee_assigned = alloc_hours.sum(axis=1)
project_filled = alloc_hours.sum(axis=0)
unfilled_projects = remaining_project_hours[remaining_project_hours > 0]
idle_employees = remaining_employee_hours[remaining_employee_hours > 0]

weighted_score = (alloc_hours * compat).sum().sum() / (alloc_hours.sum().sum() if alloc_hours.sum().sum() > 0 else 1)

# Impressão
print("M1 - Employee skills (0-3):")
print(M1)
print("\nM2 - Employee availability (hours):")
print(M2)
print("\nM3 - Project skill requirements (0-3):")
print(M3)
print("\nM4 - Project hours required:")
print(M4)
print("\nM5 - Compatibility (sum min of skills):")
print(compat)
print("\nM5 normalized (0-1):")
print(compat_norm.round(3))
print("\nAllocation (hours assigned Employee x Project):")
print(alloc_hours)
print("\nAssigned hours per employee:")
print(employee_assigned.to_frame("AssignedHours"))
print("\nAssigned hours per project:")
print(project_filled.to_frame("FilledHours"))
print("\nRemaining project hours (unfilled):")
print(remaining_project_hours.to_frame("RemainingProjectHours"))
print("\nRemaining employee hours (idle):")
print(remaining_employee_hours.to_frame("RemainingEmployeeHours"))
print("\nWeighted compatibility score (avg compatibility per allocated hour): {:.3f}".format(weighted_score))

# Salva CSV
csv_path = "resource_allocation.csv"
alloc_hours.to_csv(csv_path)
print(f"\nArquivo salvo: {csv_path}")
