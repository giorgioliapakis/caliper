export default function AuthLayout({ children }: LayoutProps<"/">) {
  return (
    <main className="bg-stripes flex min-h-dvh items-center justify-center bg-canvas px-4 py-10">{children}</main>
  );
}
