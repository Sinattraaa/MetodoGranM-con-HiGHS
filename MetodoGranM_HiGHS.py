import numpy as np
from highspy import Highs, ObjSense
M = 10000
objetivo_tipo = "MAX"
coeficientes_objetivo = [15.8 , 32.5 , 48.75 , 35.20 , 28.4 , 42.6 , 65.8 , 22.9 , 31.45 , 12.3]
restricciones = [
    # Ejemplo: 2x1 + 3x2 + x3 + 2x4 <= 20
    ([2.5 , 3.8 , 4.5 , 3.2 , 1.8 , 4.2 , 5.2 , 2.3 , 2.8 , 0.6], "<=", 30000),
    ([1.2 , 1.8 , 2.5 , 1.1 , 1.6 , 2.2 , 3.2 , 1.4 , 1.3 , 0.9 ], "<=", 18000),
    ([0.55 , 0.92 , 1.35 , 1.08 , 0.62 , 1.42 , 1.85 , 0.7 , 0.95 , 0.35 ], "<=", 5000),
    ([0.95 , 1.45 , 2.05 , 1.65 , 0.85 , 1.95 , 2.45 , 1.15 , 1.35 , 0.55], "<=", 7200),
    ([0.42 , 0.68 , 0.95 , 0.82 , 0.48 , 0.88 , 1.25 , 0.58 , 0.72 , 0.28], "<=", 3500),
    ([0 , 0 , 0 , 1 , 1 , 0 , 0 , 0 , 0 , 0], ">=", 1500),
    ([0 , 0 , 1 , 0 , 0 , 0 , 0 , 0 , 0 , 0], ">=", 800),
    ([0 , 0 , 0 , 0 , 0 , 1 , 0 , 0 , 0 , 0], "<=", 1200),
    ([1 , 1 , 1 , 0 , 0 , 0 , 1 , 1 , 0 , 0], "<=", 6000),
    ([2.5 , 3.2 , -2.0 , 1.8 , 0 , 0 , -1.5 , 2.2 , 0 , 0], "<=", 4000),
]
num_vars_decision = len(coeficientes_objetivo)
num_restricciones = len(restricciones)

# Contar variables de holgura, exceso y artificiales necesarias
num_holgura = 0      # Para restricciones <=
num_exceso = 0       # Para restricciones >=
num_artificiales = 0 # Para restricciones = y >=

vars_por_restriccion = []

for coefs, tipo, rhs in restricciones:
    info = {"tipo": tipo}
    
    if tipo == "<=":
        info["holgura"] = num_holgura
        num_holgura += 1
    elif tipo == "=":
        info["artificial"] = num_artificiales
        num_artificiales += 1
    elif tipo == ">=":
        info["exceso"] = num_exceso
        info["artificial"] = num_artificiales
        num_exceso += 1
        num_artificiales += 1
    
    vars_por_restriccion.append(info)
# Total de variables
total_vars = num_vars_decision + num_holgura + num_exceso + num_artificiales
print("=" * 60)
print("CONFIGURACIÓN DEL PROBLEMA")
print("=" * 60)
print(f"Variables de decisión: {num_vars_decision}")
print(f"Variables de holgura: {num_holgura}")
print(f"Variables de exceso: {num_exceso}")
print(f"Variables artificiales: {num_artificiales}")
print(f"Total de variables: {total_vars}")
print(f"Número de restricciones: {num_restricciones}")
print(f"Tipo de optimización: {objetivo_tipo}")
print("=" * 60)
print()

h = Highs()
h.setOptionValue("log_to_console", False)

inf = h.getInfinity()
# Construir vector de costos
costos = []
# Variables de decisión
costos.extend(coeficientes_objetivo)
# Variables de holgura (costo 0)
costos.extend([0.0] * num_holgura)
# Variables de exceso (costo 0)
costos.extend([0.0] * num_exceso)
# Variables artificiales (penalización M)
if objetivo_tipo == "MAX":
    costos.extend([-M] * num_artificiales)
else:
    costos.extend([M] * num_artificiales)
costos_array = np.array(costos, dtype=float)
# Límites de las variables (todas >= 0)
limite_inf = np.zeros(total_vars)
limite_sup = np.full(total_vars, inf)
# Añadir variables
h.addCols(
    total_vars,
    costos_array,
    limite_inf,
    limite_sup,
    0,
    np.array([], dtype=np.int32),
    np.array([], dtype=np.int32),
    np.array([])
)
# =============================
# AÑADIR RESTRICCIONES
# =============================
idx_holgura = num_vars_decision
idx_exceso = num_vars_decision + num_holgura
idx_artificial = num_vars_decision + num_holgura + num_exceso

for i, (coefs, tipo, rhs) in enumerate(restricciones):
    info = vars_por_restriccion[i]
    
    # Construir índices y valores para esta restricción
    indices = []
    valores = []
    
    # Variables de decisión
    for j, coef in enumerate(coefs):
        if coef != 0:
            indices.append(j)
            valores.append(float(coef))
    
    # Variable de holgura (para <=)
    if "holgura" in info:
        indices.append(idx_holgura + info["holgura"])
        valores.append(1.0)
    
    # Variable de exceso (para >=)
    if "exceso" in info:
        indices.append(idx_exceso + info["exceso"])
        valores.append(-1.0)
    
    # Variable artificial (para = y >=)
    if "artificial" in info:
        indices.append(idx_artificial + info["artificial"])
        valores.append(1.0)
    
    # Añadir la restricción como igualdad
    h.addRow(
        float(rhs),
        float(rhs),
        len(indices),
        np.array(indices, dtype=np.int32),
        np.array(valores, dtype=float)
    )
# =============================
# OBJETIVO
# =============================
if objetivo_tipo == "MAX":
    h.changeObjectiveSense(ObjSense.kMaximize)
else:
    h.changeObjectiveSense(ObjSense.kMinimize)

h.run()

solucion = h.getSolution()
estado = h.getModelStatus()
print("\n" + "=" * 60)
print("SOLUCIÓN - MÉTODO DE LA GRAN M")
print("=" * 60)
print(f"Estado: {estado}\n")

print("VARIABLES DE DECISIÓN:")
Z_real = 0
for i in range(num_vars_decision):
    valor = solucion.col_value[i]
    print(f"  x{i+1} = {valor:.4f}")
    Z_real += coeficientes_objetivo[i] * valor
print(f"\nVALOR DE LA FUNCIÓN OBJETIVO:")
print(f"  Z* = {Z_real:.4f}")

if num_holgura > 0:
    print(f"\nVARIABLES DE HOLGURA:")
    for i in range(num_holgura):
        idx = num_vars_decision + i
        print(f"  s{i+1} = {solucion.col_value[idx]:.4f}")

if num_exceso > 0:
    print(f"\nVARIABLES DE EXCESO:")
    for i in range(num_exceso):
        idx = num_vars_decision + num_holgura + i
        print(f"  e{i+1} = {solucion.col_value[idx]:.4f}")

if num_artificiales > 0:
    print(f"\nVARIABLES ARTIFICIALES:")
    todas_cero = True
    for i in range(num_artificiales):
        idx = num_vars_decision + num_holgura + num_exceso + i
        valor = solucion.col_value[idx]
        es_cero = abs(valor) < 0.001
        if not es_cero:
            todas_cero = False
        print(f"  A{i+1} = {valor:.4f}  {'✓' if es_cero else '✗ DEBE SER 0'}")
    print()
    if todas_cero:
        print("✓ SOLUCIÓN ÓPTIMA FACTIBLE")
    else:
        print("✗ NO HAY SOLUCIÓN FACTIBLE (variables artificiales ≠ 0)")

print(f"\nVERIFICACIÓN DE RESTRICCIONES:")
for i, (coefs, tipo, rhs) in enumerate(restricciones):
    # Asegurarse de que coefs tenga la longitud correcta
    if len(coefs) < num_vars_decision:
        # Si es más corta, extender con ceros
        coefs_completos = list(coefs) + [0] * (num_vars_decision - len(coefs))
    else:
        coefs_completos = coefs
    
    suma = sum(coefs_completos[j] * solucion.col_value[j] for j in range(num_vars_decision))
    
    if tipo == "<=":
        cumple = suma <= rhs + 0.001
        simbolo = "<="
    elif tipo == "=":
        cumple = abs(suma - rhs) < 0.001
        simbolo = "="
    else:  # >=
        cumple = suma >= rhs - 0.001
        simbolo = ">="
    print(f"  R{i+1}: {suma:.4f} {simbolo} {rhs}  {'✓' if cumple else '✗'}")
