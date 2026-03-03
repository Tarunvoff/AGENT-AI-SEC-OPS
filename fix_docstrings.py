"""Fix escaped docstrings in integrated_system.py"""

# Read the file
with open('backend/integrated_system.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace literal escape sequences with actual characters
content = content.replace(r'\"\"\"', '"""')
content = content.replace(r'\n', '\n')

# Write back
with open('backend/integrated_system.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed escaped docstrings in integrated_system.py")
