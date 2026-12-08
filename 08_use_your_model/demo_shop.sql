CREATE TABLE customers (customer_id INT, name TEXT, city TEXT);
INSERT INTO customers VALUES (1, 'Asha', 'Pune'), (2, 'Ravi', 'Mumbai'), (3, 'Meera', 'Pune'), (4, 'John', 'Delhi'), (5, 'Sara', 'Mumbai');
CREATE TABLE products (product_id INT, product_name TEXT, category TEXT, price REAL);
INSERT INTO products VALUES (1, 'Laptop', 'Electronics', 65000), (2, 'Phone', 'Electronics', 30000), (3, 'Desk', 'Furniture', 12000), (4, 'Chair', 'Furniture', 6000);
CREATE TABLE orders (order_id INT, customer_id INT, product_id INT, quantity INT, order_date TEXT);
INSERT INTO orders VALUES (1, 1, 1, 1, '2026-01-10'), (2, 1, 4, 2, '2026-02-03'), (3, 2, 2, 1, '2026-02-14'), (4, 3, 3, 1, '2026-03-01'), (5, 3, 2, 2, '2026-03-09'), (6, 4, 1, 1, '2026-03-20'), (7, 5, 4, 4, '2026-04-02'), (8, 2, 3, 1, '2026-04-18');