import random


# MODELO


class Perceptron:

    def __init__(self):
        # resultado = x1*w1 + x2*w2 + bias
        self.w1 = random.uniform(-1,1)
        self.w2 = random.uniform(-1,1)
        self.bias = random.uniform(-1,1)

    def prediccion(self,x1,x2):

        resultado = self.w1 * x1 + self.w2 * x2 + self.bias

        if resultado >= 0:
            return 1
        else:
            return 0



# ENTRENAMIENTO


def train(perceptron,tablaNAND, rango_de_aprendizaje = 0.1, generaciones = 20):

    print("===== CAMPO 1 MODELO =====")

    print("Pesos iniciales:")
    print ("w1:", round(perceptron.w1,2),
           "w2:", round(perceptron.w2,2),
           "bias:", round(perceptron.bias,2)
    )


    for generacion in range(generaciones):

        for x1,x2, y_real in tablaNAND:

            y_prediccion = perceptron.prediccion(x1,x2)

            error = y_real - y_prediccion

            perceptron.w1 += rango_de_aprendizaje * error * x1
            perceptron.w2 += rango_de_aprendizaje * error * x2
            perceptron.bias += rango_de_aprendizaje * error


        print(f"Generacion {generacion+1}: "
              f"w1={round(perceptron.w1,2)} "
              f"w2={round(perceptron.w2,2)} "
              f"bias={round(perceptron.bias,2)} "
        )



# PRUEBA


def prueba(perceptron, tablaNAND):

    print("\n===== CAMPO 3 PRUEBA =====")

    for x1,x2, _ in tablaNAND:

        resultado = perceptron.prediccion(x1,x2)

        print(f"{x1} NAND {x2} = {resultado}")



# MAIN


def main ():

    # TABLA NAND
    tablaNAND = [
        (0,0,1),
        (0,1,1),
        (1,0,1),
        (1,1,0)
    ]

    perceptron = Perceptron()

    print("\n===== CAMPO 2 ENTRENAMIENTO =====")

    train(perceptron, tablaNAND, rango_de_aprendizaje=0.1, generaciones=15)

    prueba(perceptron, tablaNAND)


if __name__ == "__main__":
    main()