import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = "Artificial intelligence safety requires careful evaluation of model behaviour."

token_ids = tokenizer.encode(text)

print(token_ids)
print(len(token_ids))
print(tokenizer.decode(token_ids))