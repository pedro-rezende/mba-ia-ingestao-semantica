from search import search_prompt

def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return
    
    print("\nFaça sua pergunta:\n")
    while True:
        try:
            question = input("Pergunta: ")
            if question.strip().lower() in ['sair', 'exit', 'quit']:
                print("Encerrando o chat...")
                break
            
            response = chain.invoke(question)
            print(f"Resposta: {response}\n")
            print("---\n")
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
            break
        except Exception as e:
            print(f"Erro: {e}")

if __name__ == "__main__":
    main()